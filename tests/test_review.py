"""Human review gate tests. No model, no provider, no network.

    pytest -q tests/test_review.py

The gates are the one place the flow stops being a straight line, so what is
worth testing is the branch: that a pause happens, that it offers the human
exactly the files the next stage will read, and that each of the three answers
— approve, edit, revise — puts the graph where it says it does.

Every run here drives the real graph with a scripted model, the same way
test_flow.py does; the only thing faked is the human, who answers with a
`Command(resume=...)`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from doc_comparer import (
    Corpus, Renderer, build_flow, load_config, pending_review, run_flow, stage_names,
    stream,
)

from test_compare import Scripted, call
from test_flow import comparer_script, writer_script
from test_skills import Capturing

ROOT = Path(__file__).resolve().parent.parent


# ── fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Corpus:
    from pypdf import PdfWriter

    folder = tmp_path_factory.mktemp("review-pdfs")
    for name, pages in (("alpha", 2), ("beta", 3)):
        w = PdfWriter()
        for _ in range(pages):
            w.add_blank_page(200, 200)
        with open(folder / f"{name}.pdf", "wb") as fh:
            w.write(fh)
    return Corpus(folder, {})


@pytest.fixture
def cfg() -> dict:
    """A fresh copy per test — these tests flip `review.enabled`."""
    c = load_config(ROOT / "agent_config.yaml")
    c["review"] = {**c["review"], "enabled": True}
    return c


class Conversations(Capturing):
    """Capturing, plus the whole message list of every turn it is asked for.

    Capturing keeps messages[0], the system prompt. The revision prompt is
    prepended to the *task* prompt, which arrives as the human message, so the
    gate tests need the rest of the conversation too.
    """

    turns: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
        self.turns.append([str(m.content) for m in messages])
        return super()._generate(messages, stop, run_manager, **kw)


def scripted(comparer=None, writer=None) -> dict:
    return {"comparer": comparer or Scripted(script=comparer_script()),
            "writer": writer or Scripted(script=writer_script())}


def start(flow, thread: str, view=None) -> dict | None:
    """Run to the first pause and return its payload."""
    run_flow(flow, "compare them", {"recursion_limit": 80, "thread_id": thread},
             view or Renderer({"show_thinking": False}))
    return pending_review(flow, thread)


def resume(flow, thread: str, answer: dict, view=None) -> dict:
    """Answer a gate the way app.py does, and run on to the next stop."""
    return stream(flow, Command(resume=answer),
                  {"recursion_limit": 80, "thread_id": thread},
                  view or Renderer({"show_thinking": False}))


# ── the pause ──────────────────────────────────────────────────────────────

def test_the_gate_pauses_after_the_comparer(corpus, cfg):
    flow = build_flow(cfg, corpus, models=scripted())
    payload = start(flow, "r-pause")

    assert payload is not None, "the flow ran past the gate instead of stopping"
    assert payload["stage"] == "comparer"
    # the writer has not run: no report, and the graph is sitting on the gate
    assert "/COMPARISON.md" not in flow.get_state(
        {"configurable": {"thread_id": "r-pause"}}).values["files"]


def test_the_payload_shows_what_the_stage_wrote(corpus, cfg):
    flow = build_flow(cfg, corpus, models=scripted())
    payload = start(flow, "r-shows")

    assert set(payload["files"]) == {"/survey.md", "/questions.md",
                                     "/notes/alpha.md", "/handoff.md"}
    assert payload["files"]["/questions.md"] == "Q1?"
    # the comparer's uncontracted scratch file is not the stage's output, so it
    # never crossed the boundary and is not the human's to review
    assert "/scratch.md" not in payload["files"]


def test_editable_is_exactly_what_the_next_stage_reads(corpus, cfg):
    """Derived from the config, not written down: editing a file the writer will
    not read would be a change with no effect."""
    flow = build_flow(cfg, corpus, models=scripted())
    payload = start(flow, "r-editable")

    writer_reads = {"/survey.md", "/questions.md", "/notes/alpha.md", "/handoff.md"}
    assert set(payload["editable"]) == writer_reads
    assert payload["editable"] == sorted(payload["editable"])


def test_the_last_gate_offers_its_own_output(corpus, cfg):
    """review_report has no next stage, so the editable set falls back to the
    writer's own `writes`."""
    flow = build_flow(cfg, corpus, models=scripted())
    start(flow, "r-last")
    resume(flow, "r-last", {"action": "approve"})
    payload = pending_review(flow, "r-last")

    assert payload["stage"] == "writer"
    assert payload["editable"] == ["/COMPARISON.md"]
    assert "Comparison" in payload["files"]["/COMPARISON.md"]


# ── approve ────────────────────────────────────────────────────────────────

def test_approve_runs_the_writer(corpus, cfg):
    flow = build_flow(cfg, corpus, models=scripted())
    start(flow, "r-approve")
    resume(flow, "r-approve", {"action": "approve"})
    final = resume(flow, "r-approve", {"action": "approve"})

    assert pending_review(flow, "r-approve") is None
    assert [n["stage"] for n in final["stage_notes"]] == ["ingest", "comparer", "writer"]
    assert "/COMPARISON.md" in final["files"]
    assert [r["action"] for r in final["reviews"]] == ["approve", "approve"]


# ── edit ───────────────────────────────────────────────────────────────────

def test_an_edit_reaches_the_writer(corpus, cfg):
    """The point of editing at the gate: the next stage reads the human's text,
    not the agent's. Checked at the seam, where the writer is handed its files."""
    flow = build_flow(cfg, corpus, models=scripted())
    start(flow, "r-edit")

    import doc_comparer.flow as flowmod
    real_select, handed = flowmod.select, []

    def spy(files, globs):
        out = real_select(files, globs)
        handed.append((tuple(sorted(globs)), out))
        return out

    flowmod.select = spy
    try:
        resume(flow, "r-edit", {"action": "approve",
                                "files": {"/questions.md": "Q1? Rewritten by a human."}})
    finally:
        flowmod.select = real_select

    # The LAST matching call, not the first: the gate re-executes from the top
    # on resume and re-selects the pre-edit files before the writer ever runs —
    # and its `writes` globs happen to be the writer's `reads`. That the writer
    # is last is the ordering the graph guarantees.
    reads = tuple(sorted(cfg["agents"]["writer"]["reads"]))
    given = [out for globs, out in handed if globs == reads][-1]
    assert given["/questions.md"]["content"] == "Q1? Rewritten by a human."
    # the untouched files keep the agent's text, and the edited entry keeps the
    # rest of its FileData rather than being replaced by a bare string
    assert given["/survey.md"]["content"] == "alpha p.1"
    assert given["/questions.md"]["encoding"] == "utf-8"

    state = flow.get_state({"configurable": {"thread_id": "r-edit"}}).values
    assert state["files"]["/questions.md"]["content"] == "Q1? Rewritten by a human."


def test_an_edit_does_not_count_as_a_revision(corpus, cfg):
    """Approving with edits continues; only `revise` loops."""
    flow = build_flow(cfg, corpus, models=scripted())
    start(flow, "r-edit-route")
    resume(flow, "r-edit-route", {"action": "approve", "files": {"/survey.md": "edited"}})

    assert pending_review(flow, "r-edit-route")["stage"] == "writer"


# ── revise ─────────────────────────────────────────────────────────────────

def test_revise_runs_the_stage_again_with_the_comments(corpus, cfg):
    comparer = Conversations(script=comparer_script() * 2)
    comparer.turns = []
    flow = build_flow(cfg, corpus, models=scripted(comparer=comparer))

    start(flow, "r-revise")
    first_pass = len(comparer.turns)
    resume(flow, "r-revise", {"action": "revise",
                              "comments": "Question 3 is two questions in a trenchcoat."})

    assert len(comparer.turns) > first_pass, "the comparer did not run again"
    # the second run starts from a fresh conversation whose human turn carries
    # the revision prompt with the comments substituted into it
    human = comparer.turns[first_pass][-1]
    assert "Revision requested" in human
    assert "two questions in a trenchcoat" in human
    assert "{comments}" not in human
    # and the first run was not told any of that
    assert "Revision requested" not in comparer.turns[0][-1]

    # it is paused on the comparer's gate again, not the writer's
    assert pending_review(flow, "r-revise")["stage"] == "comparer"


def test_a_revising_stage_can_see_its_own_previous_output(corpus, cfg):
    """`comparer` has `reads: []`. Without the seeding it would be asked to
    revise a draft it cannot read."""
    comparer = Conversations(script=comparer_script() * 2)
    comparer.turns = []
    flow = build_flow(cfg, corpus, models=scripted(comparer=comparer))

    import doc_comparer.flow as flowmod
    real_select, handed = flowmod.select, []

    def spy(files, globs):
        out = real_select(files, globs)
        handed.append(tuple(sorted(out)))
        return out

    start(flow, "r-sees")
    flowmod.select = spy
    try:
        resume(flow, "r-sees", {"action": "revise", "comments": "sharpen Q1"})
    finally:
        flowmod.select = real_select

    seeded = next(h for h in handed if "/questions.md" in h)
    assert set(seeded) == {"/survey.md", "/questions.md", "/notes/alpha.md", "/handoff.md"}


def test_revise_then_approve_reaches_the_end(corpus, cfg):
    comparer = Conversations(script=comparer_script() * 2)
    comparer.turns = []
    flow = build_flow(cfg, corpus, models=scripted(comparer=comparer))

    start(flow, "r-loop")
    resume(flow, "r-loop", {"action": "revise", "comments": "again please"})
    resume(flow, "r-loop", {"action": "approve"})
    final = resume(flow, "r-loop", {"action": "approve"})

    assert pending_review(flow, "r-loop") is None
    assert [n["stage"] for n in final["stage_notes"]] == \
        ["ingest", "comparer", "comparer", "writer"]
    assert [r["action"] for r in final["reviews"]] == ["revise", "approve", "approve"]
    assert "/COMPARISON.md" in final["files"]


# ── disabled ───────────────────────────────────────────────────────────────

def test_disabled_review_is_the_old_linear_path(corpus, cfg):
    """What main.py runs. The gate nodes are still wired; they just do nothing."""
    cfg["review"] = {**cfg["review"], "enabled": False}
    flow = build_flow(cfg, corpus, models=scripted())
    final = run_flow(flow, "go", {"recursion_limit": 80, "thread_id": "r-off"},
                     Renderer({"show_thinking": False}))

    assert pending_review(flow, "r-off") is None
    assert [n["stage"] for n in final["stage_notes"]] == ["ingest", "comparer", "writer"]
    assert final["report"] == final["files"]["/COMPARISON.md"]["content"]
    assert final.get("reviews", []) == []


def test_stage_names_list_the_gates_only_when_they_can_pause(cfg):
    assert stage_names(cfg) == ["ingest", "comparer", "review_compare",
                                "writer", "review_report"]
    assert stage_names({**cfg, "review": {"enabled": False}}) == \
        ["ingest", "comparer", "writer"]
    assert stage_names() == ["ingest", "comparer", "writer"]
