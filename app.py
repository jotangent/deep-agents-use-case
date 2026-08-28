"""Document Comparer — Streamlit front end.

    pip install -e .        # once
    streamlit run app.py

The only front end. Renderer already accepts any file-like `out`, so the live
plan/tool/delegation view is reused verbatim rather than reimplemented for the
browser.

Documents arrive by upload (which is what a hosted deployment needs — there is
no user filesystem to point at) or by server-side path when running locally.

The review gates need a human in front of them, so a run is not one call but a
phase held in session_state:

    idle -> running -> paused -> running -> ... -> done

Streamlit re-executes this file top to bottom on every interaction, which is
what makes that necessary: the compiled flow, the corpus, the thread_id and the
live view's accumulated lines all have to survive a rerun, or resuming a paused
run would rebuild the graph the checkpoints belong to and orphan it.

The page is laid out as ONE PANEL PER STAGE, in graph order, all of them present
from the start. A stage's panel holds its own plan, its own activity log, the
files it wrote and the three review buttons; the buttons are disabled until that
stage is the one waiting on you. The alternative — a single panel that changes
identity as the run moves — hides the shape of the flow behind whatever is
happening this second, and gives you nowhere to look back at what the comparer
did while the writer is running.
"""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from doc_comparer.config import REPO_ROOT, load_config, setup_langsmith
from doc_comparer.corpus import Corpus
from doc_comparer.graph import (
    STAGES, build_flow, pending_review, run_flow, stage_names, stream,
)
from doc_comparer.model import provider
from doc_comparer.renderer import MARKS, Renderer

REPORT_NAME = "/COMPARISON.md"

# Where a stage stands, for its panel header and its buttons. Only `review`
# enables the controls — everything else is a reason they are greyed out.
STATUS = {
    "waiting": ("○", "waiting its turn"),
    "running": ("◐", "running…"),
    "review": ("◆", "waiting for your review"),
    "done": ("●", "approved"),
}

# Lines printed before any stage has started (there are none today, but the
# renderer must have somewhere to put them rather than crash on stage=None).
PRELUDE = "_"


# ── plumbing ───────────────────────────────────────────────────────────────

class LiveView(Renderer):
    """Renderer that repaints each stage's fixed slots instead of growing a
    transcript.

    `Renderer` already prints to any file-like `out`, so this IS that sink: its
    `write()` accumulates bytes into lines. The lines are bucketed **per stage**,
    because each stage has its own panel — `self.stage` is the bucket, and
    `Renderer` maintains it from the streamed namespace already. Each bucket
    keeps only the last `tail` lines, inside a fixed-height scroll box, so no
    panel grows the page.

    Plans are bucketed the same way. `Renderer.last_todos` is one running value
    across the whole flow; the panels need one per stage, so a change is
    attributed to whichever stage was streaming when it happened.

    Repaints are throttled: a fast run emits lines quicker than the browser can
    usefully repaint, and painting per line makes the whole run crawl.

    A run that pauses at a gate comes back as a NEW LiveView on the other side
    of the rerun, so what it has accumulated has to be handed across explicitly
    — `snapshot` out, `restore` in. Without that every panel would blank at
    every gate.
    """

    def __init__(self, cfg: dict, sections: dict, tail: int = 60,
                 interval: float = 0.2):
        super().__init__({**cfg, "show_plan": False}, out=self)
        self.sections = sections        # {role: {"plan": slot, "log": slot}}
        self.tail, self.interval = tail, interval
        self.lines: dict[str, list[str]] = {}
        self.todos: dict[str, list] = {}
        self._buf = ""
        self._last = 0.0

    # -- file-like sink Renderer prints into --
    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            bucket = self.lines.setdefault(self.stage or PRELUDE, [])
            bucket.append(line)
            del bucket[:-self.tail]
        return len(s)

    def flush(self) -> None:
        pass

    # -- carrying the run across a rerun --
    def snapshot(self) -> dict:
        """Everything a fresh LiveView needs to look like this one."""
        return {"lines": {k: list(v) for k, v in self.lines.items()},
                "todos": dict(self.todos), "stage": self.stage,
                "stats": dict(self.stats), "seen": set(self.seen)}

    def restore(self, snap: dict | None) -> None:
        if not snap:
            return
        self.lines = {k: list(v) for k, v in snap["lines"].items()}
        self.todos = dict(snap["todos"])
        self.stage = snap["stage"]
        self.stats = dict(snap["stats"])
        self.seen = set(snap["seen"])

    # -- painting --
    def handle(self, ns: tuple, chunk: dict) -> None:
        before = self.last_todos
        super().handle(ns, chunk)
        # `last_todos` is reassigned to a new list only when the plan changed,
        # so identity tells us this plan belongs to the stage streaming now —
        # rather than attributing the comparer's plan to the writer.
        if self.stage and self.last_todos is not before:
            self.todos[self.stage] = self.last_todos
        if time.monotonic() - self._last >= self.interval:
            self.paint()

    def paint(self) -> None:
        self._last = time.monotonic()
        for role, slots in self.sections.items():
            paint_slots(slots, self.lines.get(role), self.todos.get(role))

    @property
    def text(self) -> str:
        """The whole run's log, stages in graph order — for the bottom expander."""
        out = list(self.lines.get(PRELUDE) or [])
        for role in STAGES:
            out += self.lines.get(role) or []
        return "\n".join(out)


def paint_slots(slots: dict, lines: list[str] | None, todos) -> None:
    """Fill one stage panel's two slots. Used live and from a snapshot alike."""
    slots["plan"].markdown(plan_markdown(todos))
    slots["log"].code("\n".join(lines or []) or "nothing yet", language="text")


def plan_markdown(todos) -> str:
    """The agent's todo list as markdown — completed items struck through."""
    if not todos:
        return "*No plan yet.*"
    out = []
    for t in todos:
        status = t.get("status", "pending") if isinstance(t, dict) else "pending"
        text = t.get("content", "") if isinstance(t, dict) else str(t)
        mark = MARKS.get(status, "·")
        out.append(f"{mark} ~~{text}~~" if status == "completed" else f"{mark} {text}")
    return "\n\n".join(out)


def corpus_from_uploads(files, docs_cfg: dict) -> Corpus:
    """Materialise uploaded PDFs on disk — Corpus reads a folder, not bytes."""
    folder = Path(tempfile.mkdtemp(prefix="doc-comparer-"))
    for f in files:
        name = Path(f.name).name
        (folder / (name if name.lower().endswith(".pdf") else name + ".pdf")).write_bytes(
            f.getbuffer()
        )
    return Corpus(folder, docs_cfg)


def cached_corpus(key, build) -> Corpus:
    """Build a Corpus once per distinct source and keep it in session_state.

    Streamlit reruns this file on every keystroke and every button. Building the
    corpus inline would mean a fresh tempdir and a full re-parse of every PDF
    each time — and, worse, a different Corpus object than the one the compiled
    flow closed over.
    """
    if st.session_state.get("corpus_key") != key:
        st.session_state["corpus"] = build()
        st.session_state["corpus_key"] = key
    return st.session_state["corpus"]


def extract_report(final: dict) -> tuple[str | None, list[str]]:
    """Pull /COMPARISON.md out of the final scratchpad state.

    Returns (text, all_scratchpad_paths) so a missing report can say what the
    agent did write instead of just failing.
    """
    files = final.get("files") or {}
    entry = files.get(REPORT_NAME)
    if entry is None:
        return None, sorted(files)
    text = entry.get("content", "") if isinstance(entry, dict) else str(entry)
    return text, sorted(files)


def next_stage(role: str) -> str | None:
    """The stage an approval at `role`'s gate hands off to, or None if last."""
    i = STAGES.index(role)
    return STAGES[i + 1] if i + 1 < len(STAGES) else None


def statuses(phase: str) -> dict[str, str]:
    """Where each stage stands — one of STATUS's keys, per stage.

    This is the only thing that decides which panel's buttons are live, so it is
    derived in one place rather than re-reasoned at each widget.
    """
    review = st.session_state.get("review") or {}
    active = st.session_state.get("active")
    approved = {r["stage"] for r in st.session_state.get("reviews") or []
                if r["action"] == "approve"}
    out = {}
    for role in STAGES:
        if phase == "done":
            out[role] = "done"
        elif phase == "paused" and review.get("stage") == role:
            out[role] = "review"
        elif phase == "running" and active == role:
            out[role] = "running"
        elif role in approved:
            out[role] = "done"
        else:
            out[role] = "waiting"
    return out


def reset() -> None:
    """Back to idle, dropping the flow, its checkpoints and the last result."""
    for key in list(st.session_state):
        if key not in ("corpus", "corpus_key"):
            del st.session_state[key]


def stage_section(role: str, status: str, payload: dict | None, rnd: int):
    """One stage's panel: status, live slots, the files it wrote, the controls.

    Always rendered, in graph order, whatever the phase — so the shape of the
    flow is on the page before anything runs. `mine` (this stage is the one
    paused for review) is the single switch that enables the controls; every
    other status leaves them greyed out.

    Returns the two painting slots, and the resume payload if a button was hit.
    """
    mine = status == "review"
    mark, note = STATUS[status]
    agent = cfg["agents"][role]

    st.markdown(f"### {mark} {role.title()}")
    st.caption(
        ("Approve, edit the files and approve, or send it back with comments."
         if mine else note)
        + f" · writes {', '.join(agent['writes'])}"
    )

    plan_col, log_col = st.columns([1, 2])
    plan_col.caption("Plan")
    log_col.caption("Activity")
    slots = {"plan": plan_col.empty(),
             "log": log_col.container(height=240, autoscroll=True).empty()}

    files = (payload or {}).get("files") or {}
    editable = set((payload or {}).get("editable") or [])
    edits: dict[str, str] = {}

    if not files:
        st.caption("_Nothing written yet._")
    for path, text in sorted(files.items()):
        with st.expander(path, expanded=mine and path in editable):
            if path in editable:
                # Keys carry the round: a revise loop shows the same stage and
                # the same paths again, and a reused key would keep the previous
                # round's text instead of the new payload's.
                new = st.text_area(
                    path, value=text, height=300, disabled=not mine,
                    label_visibility="collapsed", key=f"edit::{role}::{rnd}::{path}",
                )
                if mine and new != text:
                    edits[path] = new
            else:
                st.markdown(text or "*(empty)*")

    comments = st.text_area(
        "Comments", height=100, disabled=not mine, key=f"say::{role}::{rnd}",
        placeholder="What should change? Sent to this stage verbatim on a revision.",
    )

    ok, ok_edits, again = st.columns(3)
    answer: dict | None = None
    if ok.button("Approve", key=f"ok::{role}::{rnd}", type="primary",
                 width="stretch", disabled=not mine,
                 help="Continue with what the agent wrote."):
        answer = {"action": "approve"}
    if ok_edits.button(f"Approve with edits ({len(edits)})", width="stretch",
                       key=f"oke::{role}::{rnd}", disabled=not (mine and edits),
                       help="Continue, with your text replacing the agent's."):
        answer = {"action": "approve", "files": edits}
    if again.button("Request revision", key=f"rev::{role}::{rnd}", width="stretch",
                    disabled=not (mine and comments.strip()),
                    help="Run this stage again, with your comments and its own "
                         "previous output."):
        answer = {"action": "revise", "comments": comments.strip()}

    return slots, answer


# ── page ───────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Document Comparer", page_icon="📄", layout="wide")

try:
    cfg = load_config()
except Exception as e:  # noqa: BLE001
    st.error(f"**Config error**\n\n{e}")
    st.stop()

phase = st.session_state.setdefault("phase", "idle")

st.title("📄 Document Comparer")
st.caption(
    "Reads a set of related PDFs — policy frameworks, standards, guidance — and "
    "writes one comparison report: where they agree, where they genuinely "
    "diverge, and what none of them address."
)

# -- sidebar: what this run will use ----------------------------------------

with st.sidebar:
    # The provider and its default model come from the environment, not from
    # the config — so this reads the same place model.py will when it builds.
    st.subheader("Model")
    active = provider()
    st.write(f"**Provider** `{active}`")
    if active == "azure_openai":
        st.write(f"**Deployment** `{os.environ.get('AZURE_OPENAI_DEPLOYMENT', '—')}`")
        st.write(f"**API version** `{os.environ.get('AZURE_OPENAI_API_VERSION', '2024-10-21')}`")
    else:
        st.write(f"**Endpoint** `{os.environ.get('DATABRICKS_ENDPOINT', '—')}`")
    # An agent that names its own model for this provider overrides that default.
    for role in STAGES:
        if name := (cfg["agents"][role]["model"] or {}).get(active):
            st.write(f"**{role}** `{name}`")
    st.caption("Change these in `.env` — the per-agent ones in that agent's "
               "`agent.yaml`.")

    st.subheader("Run")
    show_thinking = st.toggle(
        "Show live activity", value=bool((cfg.get("run") or {}).get("show_thinking", True))
    )
    recursion_limit = st.number_input(
        "Recursion limit", 20, 500,
        value=int((cfg.get("run") or {}).get("recursion_limit", 200)), step=10,
        help="Maximum agent steps before LangGraph aborts the run.",
    )

    st.subheader("Tracing")
    st.write(setup_langsmith())

    # The stage list comes from graph.py, the rest from the config, so a skill
    # or a subagent added under agents/ appears here unchanged.
    st.subheader("Flow")
    st.write(" → ".join(stage_names(cfg)))
    if cfg["review"]["enabled"]:
        st.caption("Pauses after each stage for review — approve, edit, or send back.")
    for role in STAGES:
        agent = cfg["agents"][role]
        bits = [f"**{role}**"]
        if agent["subagents"]:
            bits.append("delegates to "
                        + ", ".join(f"`{s['name']}`" for s in agent["subagents"]))
        if agent["skills"]:
            bits.append("skills " + ", ".join(f"`{s}`" for s in agent["skills"]))
        st.caption(" · ".join(bits))

# -- 1 · documents, question, and the button that starts the run -------------

st.subheader("1 · Documents")

if phase == "idle":
    source = st.radio(
        "Where are the PDFs?",
        ["Upload", "Server folder"],
        horizontal=True,
        help="Upload works anywhere, including a hosted deployment. Server folder "
             "reads a path on the machine running this app.",
    )

    docs_cfg = cfg.get("docs") or {}
    corpus: Corpus | None = None
    corpus_error: str | None = None

    if source == "Upload":
        uploads = st.file_uploader(
            "Two or more related PDFs", type=["pdf"], accept_multiple_files=True
        )
        if uploads:
            try:
                corpus = cached_corpus(
                    ("upload", tuple((f.name, f.size) for f in uploads)),
                    lambda: corpus_from_uploads(uploads, docs_cfg),
                )
            except ValueError as e:
                corpus_error = str(e)
    else:
        folder = st.text_input("Folder path", placeholder="~/Documents/ai-governance")
        if folder.strip():
            path = folder.strip().strip("'\"")
            try:
                corpus = cached_corpus(("folder", path), lambda: Corpus(path, docs_cfg))
            except ValueError as e:
                corpus_error = str(e)

    if corpus_error:
        st.error(corpus_error)

    if corpus:
        st.success(f"{len(corpus.docs)} documents loaded")
        with st.expander("Corpus listing", expanded=True):
            st.code(corpus.listing(), language="text")
            if any(not p.strip() for pages in corpus.docs.values() for p in pages):
                st.info(
                    "Some pages have no extractable text — that is normal for scanned "
                    "or image-only PDFs, and the agent is told which pages it could "
                    "not read."
                )

    question = st.text_area("What should the agent do?", value=cfg["question"], height=110)

    if st.button("Compare documents", type="primary", width="stretch",
                 disabled=corpus is None or not question.strip(),
                 help=None if corpus else "Add documents first."):
        # Built ONCE, here. The flow holds this corpus in its node closures and
        # its MemorySaver holds the checkpoints a paused run resumes from, so
        # rebuilding it on a later rerun would orphan that run. The thread_id is
        # per run rather than the default "compare", or two runs in one session
        # would write over each other's checkpoints.
        st.session_state.update(
            flow=build_flow(cfg, corpus), question=question,
            thread_id=uuid.uuid4().hex, phase="running", elapsed=0.0, round=0,
            active=STAGES[0], gates={},
        )
        st.rerun()

else:
    corpus = st.session_state["corpus"]
    recap, restart = st.columns([4, 1])
    recap.caption(f"{len(corpus.docs)} documents · `{corpus.folder}`")
    if restart.button("Start over", width="stretch", disabled=phase == "running"):
        reset()
        st.rerun()

# -- one panel per stage, always present -------------------------------------

state = statuses(phase)
gates = st.session_state.get("gates") or {}
rnd = st.session_state.get("round", 0)
sections: dict[str, dict] = {}
answered: tuple[str, dict] | None = None

for role in STAGES:
    st.divider()
    slots, answer = stage_section(role, state[role], gates.get(role), rnd)
    sections[role] = slots
    if answer:
        answered = (role, answer)

# Painted from the last snapshot on every rerun; during a run the LiveView below
# takes over and repaints them live.
snap = st.session_state.get("live") or {}
for role, slots in sections.items():
    paint_slots(slots, (snap.get("lines") or {}).get(role),
                (snap.get("todos") or {}).get(role))

# -- a button was hit: hand the answer back to the paused graph ---------------

if answered:
    role, answer = answered
    if edits := answer.get("files"):
        # Keep this panel showing what actually went forward, not what the
        # agent originally wrote.
        gates[role]["files"] = {**gates[role]["files"], **edits}
    live = st.session_state.setdefault("live", {})
    live.setdefault("lines", {}).setdefault(role, []).append(
        f"── {answer['action']} ".ljust(40, "─"))
    st.session_state.update(
        resume=Command(resume=answer), phase="running",
        active=role if answer["action"] == "revise" else next_stage(role),
    )
    st.session_state.pop("review", None)
    st.rerun()

# -- running: stream one leg of the flow into the panels above ----------------

if phase == "running":
    view = LiveView(
        {"show_thinking": show_thinking, "truncate": (cfg.get("run") or {}).get("truncate", 200)},
        sections,
    )
    view.restore(snap)

    flow = st.session_state["flow"]
    thread_id = st.session_state["thread_id"]
    run_cfg = {"recursion_limit": int(recursion_limit), "thread_id": thread_id}
    started = time.monotonic()

    try:
        with st.spinner("Running — this takes a few minutes for a real corpus…"):
            # A `Command(resume=...)` means a human just answered a gate; no
            # command means this is the first leg and the state is the inputs.
            resume = st.session_state.pop("resume", None)
            final = (stream(flow, resume, run_cfg, view) if resume is not None
                     else run_flow(flow, st.session_state["question"], run_cfg, view))
    except Exception as e:  # noqa: BLE001
        view.paint()
        st.session_state.update(phase="error", error=f"{type(e).__name__}\n\n{e}",
                                live=view.snapshot())
        st.error(f"**Run failed** — {type(e).__name__}\n\n{e}")
        st.stop()

    st.session_state.update(
        live=view.snapshot(), summary=view.summary(), log=view.text,
        stages=final.get("stage_notes") or [], reviews=final.get("reviews") or [],
        elapsed=st.session_state.get("elapsed", 0.0) + (time.monotonic() - started),
    )

    if payload := pending_review(flow, thread_id):
        gates[payload["stage"]] = payload
        st.session_state.update(review=payload, phase="paused", gates=gates,
                                active=None, round=rnd + 1)
    else:
        # Only now, past the last gate, does the report become a real file.
        text, paths = extract_report(final)
        saved = None
        if text is not None:
            # The repo root — see REPO_ROOT in doc_comparer.config.
            target = REPO_ROOT / "COMPARISON.md"
            target.write_text(text, encoding="utf-8")
            saved = str(target)
        st.session_state.update(phase="done", report=text, paths=paths, saved=saved,
                                active=None)
    st.rerun()

# -- error -------------------------------------------------------------------

if phase == "error":
    st.divider()
    st.error(f"**Run failed** — {st.session_state['error']}")

# -- done: the report --------------------------------------------------------

if phase == "done":
    st.divider()
    report = st.session_state.get("report")

    if report is None:
        st.error(
            f"The agent finished without writing {REPORT_NAME}. Scratchpad held: "
            f"{', '.join(st.session_state['paths']) or '(nothing)'}"
        )
    else:
        head, actions = st.columns([3, 1])
        head.subheader("COMPARISON.md")
        head.caption(f"{st.session_state['summary']} · {st.session_state['elapsed']:.0f}s")
        actions.download_button(
            "Download", report, file_name="COMPARISON.md",
            mime="text/markdown", type="primary", width="stretch",
        )
        rendered, raw = st.tabs(["Report", "Raw markdown"])
        rendered.markdown(report)
        raw.code(report, language="markdown")
        if st.session_state.get("saved"):
            st.caption(f"Also written to `{st.session_state['saved']}`")

# -- the run's own record, once there is one ---------------------------------

if phase in ("paused", "done", "error"):
    if reviews := st.session_state.get("reviews"):
        with st.expander(f"Review history ({len(reviews)})"):
            for r in reviews:
                st.write(f"**{r['stage']}** — {r['action']}"
                         + (f": {r['comments']}" if r.get("comments") else ""))
    with st.expander("Stages"):
        for note in st.session_state.get("stages") or []:
            st.write(note)
    with st.expander("Full activity log"):
        st.code(st.session_state.get("log") or "(nothing)", language="text")
