"""Document Comparer — Streamlit front end.

    streamlit run app.py

Same flow, same agent_config.yaml, same doc_comparer package as main.py. The
only thing that changes is where the run is watched: Renderer already accepts
any file-like `out`, so the live plan/tool/delegation view is reused verbatim
rather than reimplemented for the browser.

Documents arrive by upload (which is what a hosted deployment needs — there is
no user filesystem to point at) or by server-side path when running locally.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import streamlit as st

from doc_comparer import (
    Corpus, Renderer, build_flow, load_config, run_flow, setup_langsmith, stage_names,
)
from doc_comparer.renderer import MARKS

REPORT_NAME = "/COMPARISON.md"


# ── plumbing ───────────────────────────────────────────────────────────────

class LiveView(Renderer):
    """Renderer that repaints two fixed slots instead of growing a transcript.

    The plan is painted from `last_todos` into its own slot, so it refreshes in
    place rather than a fresh PLAN box being appended on every change — that is
    why Renderer is told show_plan=False. Each stage plans its own work, so the
    plan slot is captioned with the stage it belongs to. Activity keeps only
    the last `tail` lines, inside a fixed-height scroll box, so the page never
    grows.

    Repaints are throttled: a fast run emits lines quicker than the browser can
    usefully repaint, and painting per line makes the whole run crawl.
    """

    def __init__(self, cfg: dict, stage_slot, plan_slot, log_slot, stages: dict,
                 tail: int = 60, interval: float = 0.2):
        super().__init__({**cfg, "show_plan": False}, out=self)
        self.stage_slot, self.plan_slot, self.log_slot = stage_slot, plan_slot, log_slot
        self.stages = stages
        self.tail, self.interval = tail, interval
        self.lines: list[str] = []
        self._buf = ""
        self._last = 0.0

    # -- file-like sink Renderer prints into --
    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self.lines.append(line)
        del self.lines[:-self.tail]
        return len(s)

    def flush(self) -> None:
        pass

    # -- painting --
    def handle(self, ns: tuple, chunk: dict) -> None:
        super().handle(ns, chunk)
        if time.monotonic() - self._last >= self.interval:
            self.paint()

    def paint(self) -> None:
        self._last = time.monotonic()
        self.stage_slot.markdown(stage_markdown(self.stage, self.stages))
        self.plan_slot.markdown(plan_markdown(self.last_todos))
        self.log_slot.code("\n".join(self.lines) or "waiting…", language="text")

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def stage_labels(cfg: dict) -> dict[str, str]:
    """Node name -> breadcrumb label, numbered, straight off `flow:`.

    Derived rather than hardcoded so adding a stage to agent_config.yaml shows
    up here without touching this file.
    """
    return {name: f"{i} · {name.replace('-', ' ').title()}"
            for i, name in enumerate(stage_names(cfg), 1)}


def stage_markdown(stage: str | None, stages: dict[str, str]) -> str:
    """Which stage of the flow the run is in, as a breadcrumb."""
    now = stages.get(stage or "", "starting…")
    return " → ".join(f"**{s}**" if s == now else s for s in stages.values())


def plan_markdown(todos) -> str:
    """The agent's todo list as markdown — completed items struck through."""
    if not todos:
        return "*The agent has not written a plan yet.*"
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


# ── page ───────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Document Comparer", page_icon="📄", layout="wide")

try:
    cfg = load_config()
except Exception as e:  # noqa: BLE001
    st.error(f"**Config error**\n\n{e}")
    st.stop()

st.title("📄 Document Comparer")
st.caption(
    "Reads a set of related PDFs — policy frameworks, standards, guidance — and "
    "writes one comparison report: where they agree, where they genuinely "
    "diverge, and what none of them address."
)

# -- sidebar: what this run will use ----------------------------------------

with st.sidebar:
    st.subheader("Model")
    provider = cfg["model"]["provider"]
    st.write(f"**Provider** `{provider}`")
    if provider == "azure_openai":
        az = cfg["model"]["azure_openai"]
        st.write(f"**Deployment** `{az['deployment']}`")
        st.write(f"**API version** `{az.get('api_version')}`")
    else:
        st.write(f"**Endpoint** `{cfg['model']['databricks']['endpoint']}`")
    st.caption("Change these in `.env`, not here — see agent_config.yaml.")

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
    st.write(setup_langsmith(cfg["langsmith"]))

    # Read straight off the config, so a stage or a skill added to
    # agent_config.yaml appears here with no change to this file.
    st.subheader("Flow")
    st.write(" → ".join(stage_names(cfg)))
    for role in cfg["flow"]:
        agent = cfg["agents"][role]
        bits = [f"**{role}**"]
        if agent["subagents"]:
            bits.append("delegates to " + ", ".join(f"`{s}`" for s in agent["subagents"]))
        if agent["skills"]:
            bits.append("skills " + ", ".join(f"`{s}`" for s in agent["skills"]))
        st.caption(" · ".join(bits))

# -- documents ---------------------------------------------------------------

st.subheader("1 · Documents")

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
            corpus = corpus_from_uploads(uploads, docs_cfg)
        except ValueError as e:
            corpus_error = str(e)
else:
    folder = st.text_input("Folder path", placeholder="~/Documents/ai-governance")
    if folder.strip():
        try:
            corpus = Corpus(folder.strip().strip("'\""), docs_cfg)
        except ValueError as e:
            corpus_error = str(e)

if corpus_error:
    st.error(corpus_error)

if corpus:
    st.success(f"{len(corpus.docs)} documents loaded")
    st.code(corpus.listing(), language="text")
    if any(not p.strip() for pages in corpus.docs.values() for p in pages):
        st.info(
            "Some pages have no extractable text — that is normal for scanned or "
            "image-only PDFs, and the agent is told which pages it could not read."
        )

# -- question ----------------------------------------------------------------

st.subheader("2 · Question")
question = st.text_area("What should the agent do?", value=cfg["question"], height=120)

# -- run ---------------------------------------------------------------------

st.subheader("3 · Run")
go = st.button(
    "Compare documents", type="primary",
    disabled=corpus is None or not question.strip(),
    help=None if corpus else "Add documents first.",
)

if go and corpus:
    # One placeholder wraps the whole live area so it can be cleared in a single
    # call once the run ends — the report should be what you land on, not a
    # transcript you have to scroll past.
    live = st.empty()
    with live.container():
        st.caption("Stage")
        stage_slot = st.empty()
        st.caption("Plan")
        plan_slot = st.empty()
        st.caption("Activity")
        # autoscroll keeps the newest lines in view without the page growing
        log_slot = st.container(height=300, autoscroll=True).empty()

    view = LiveView(
        {"show_thinking": show_thinking, "truncate": (cfg.get("run") or {}).get("truncate", 200)},
        stage_slot, plan_slot, log_slot, stage_labels(cfg),
    )
    started = time.monotonic()
    try:
        with st.spinner("Running — this takes a few minutes for a real corpus…"):
            flow = build_flow(cfg, corpus)
            final = run_flow(flow, question, {"recursion_limit": int(recursion_limit)}, view)
    except Exception as e:  # noqa: BLE001
        view.paint()
        st.error(f"**Run failed** — {type(e).__name__}\n\n{e}")
        st.stop()

    text, paths = extract_report(final)
    saved: str | None = None
    if text is not None:
        target = Path(__file__).parent / "COMPARISON.md"
        target.write_text(text, encoding="utf-8")
        saved = str(target)

    live.empty()                       # clear the live view; results render below
    st.session_state.update(
        elapsed=time.monotonic() - started, summary=view.summary(),
        report=text, paths=paths, log=view.text, plan=view.last_todos, saved=saved,
        stages=final.get("stage_notes") or [],
    )

# -- result ------------------------------------------------------------------

if "summary" in st.session_state:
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

    with st.expander("Stages"):
        for note in st.session_state.get("stages") or []:
            st.write(note)
    with st.expander("Plan (last stage)"):
        st.markdown(plan_markdown(st.session_state.get("plan")))
    with st.expander("Activity log"):
        st.code(st.session_state.get("log") or "(nothing)", language="text")
