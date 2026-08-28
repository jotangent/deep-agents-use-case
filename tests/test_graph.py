"""Graph tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/test_graph.py

Two halves. First the straight-through flow with the gates off: the reducer that
merges the scratchpad across stages, the reads/writes contract between them, and
— the one that matters — resuming a failed run without re-running the compare
stage. Then the gates, which are the one place the flow stops being a line: that
it pauses, that it offers the human exactly what the next stage will read, and
that each of the three answers puts the graph where it says it does.

Every run here drives the REAL graph with a scripted model. The only thing faked
is the model's replies, and in the second half the human, who answers with a
`Command(resume=...)`.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from langgraph.types import Command

from doc_comparer import (
    AGENTS, Corpus, FlowState, Renderer, build_flow, file_merge, load_config,
    pending_review, run_flow, select, stage_names, stream,
)
from doc_comparer.flow import ingest_node
from doc_comparer.nodes import deep_node
from doc_comparer.skills import is_mounted

from tests.helpers import (
    Conversations, Scripted, blank_corpus, call, comparer_script, f, models,
    writer_script,
)


# ── fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Corpus:
    return Corpus(blank_corpus(tmp_path_factory.mktemp("pdfs")), {})


@pytest.fixture(scope="module")
def cfg() -> dict:
    """The shipped config with the review gates off.

    These tests are about the straight-through flow — the contract between two
    stages, and resuming a failed one. With the gates enabled every run here
    would stop at the first `interrupt()` waiting for a human. What the gates
    themselves do is tests/test_review.py.
    """
    cfg = load_config()
    cfg["review"]["enabled"] = False
    return cfg


@pytest.fixture
def gated_cfg() -> dict:
    """The shipped config with the gates ON — a fresh copy per test, because
    one of them flips `enabled` back off."""
    c = load_config()
    c["review"] = {**c["review"], "enabled": True}
    return c


# ── the reducer ────────────────────────────────────────────────────────────

def test_file_merge_merges_disjoint_writes():
    left = {"/a.md": f("a")}
    assert file_merge(left, {"/b.md": f("b")}) == {"/a.md": f("a"), "/b.md": f("b")}


def test_file_merge_overwrites_the_same_path():
    assert file_merge({"/a.md": f("old")}, {"/a.md": f("new")}) == {"/a.md": f("new")}


def test_file_merge_treats_none_as_delete():
    """deepagents' delta reducer deletes on a None value. A plain dict channel
    would store the None and hand the next stage a broken entry."""
    assert file_merge({"/a.md": f("a"), "/b.md": f("b")}, {"/a.md": None}) == {"/b.md": f("b")}


def test_file_merge_does_not_mutate_its_input():
    left = {"/a.md": f("a")}
    file_merge(left, {"/b.md": f("b")})
    assert left == {"/a.md": f("a")}


def test_file_merge_handles_empty_sides():
    assert file_merge(None, None) == {}
    assert file_merge(None, {"/a.md": f("a")}) == {"/a.md": f("a")}
    assert file_merge({"/a.md": f("a")}, None) == {"/a.md": f("a")}


def test_select_matches_globs():
    files = {"/survey.md": f("s"), "/notes/alpha.md": f("a"), "/scratch.md": f("x")}
    assert set(select(files, ["/survey.md", "/notes/*"])) == {"/survey.md", "/notes/alpha.md"}
    assert select(files, []) == {}


# ── the stages the graph wires ─────────────────────────────────────────────

# ── the graph is what flow.py wires, not what the config says ──────────────

def test_stage_names_are_the_graphs_nodes_and_gates_only_when_they_pause(corpus, cfg):
    assert stage_names() == ["ingest", "comparer", "writer"]
    nodes = build_flow(cfg, corpus, models=models()).get_graph().nodes
    assert set(stage_names()) <= set(nodes)
    # the gates are listed only when they can actually stop, so a front end's
    # breadcrumb matches the run rather than the wiring
    assert stage_names({**cfg, "review": {"enabled": True}}) == \
        ["ingest", "comparer", "review_compare", "writer", "review_report"]


def test_adding_a_stage_is_a_node_and_an_edge(corpus, cfg, monkeypatch):
    """A third stage is a directory under agents/, one entry in the AGENTS
    table, and a node and an edge in graph.py — no new Python at all. The entry
    below is the whole of it; `build_agent` does the rest from the config."""
    monkeypatch.setitem(AGENTS, "reviewer", {"tools": lambda c: [],
                                             "subagent_tools": {}})
    extended = {**cfg, "agents": {**cfg["agents"], "reviewer": {
        "system_prompt": "You check the report against the notes.",
        "task_prompt": "Review /COMPARISON.md.",
        "reads": ["/COMPARISON.md", "/handoff.md"],
        "writes": ["/REVIEW.md"],
        "report": "/REVIEW.md",
        "subagents": [], "skills": [],
        "model": cfg["agents"]["writer"]["model"],
    }}}
    stage_models = {**models(), "reviewer": Scripted(script=[
        call("write_file", {"file_path": "/REVIEW.md", "content": "Citations check out."}, "9"),
        AIMessage(content="reviewed")])}

    g = StateGraph(FlowState)
    g.add_node("ingest", ingest_node(corpus))
    for role in ("comparer", "writer", "reviewer"):
        g.add_node(role, deep_node(role, extended, corpus=corpus,
                                   model=stage_models[role]))
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "comparer")
    g.add_edge("comparer", "writer")
    g.add_edge("writer", "reviewer")
    g.add_edge("reviewer", END)

    final = run_flow(g.compile(checkpointer=MemorySaver()), "go",
                     {"recursion_limit": 80, "thread_id": "t-extend"},
                     Renderer({"show_thinking": False}))

    assert [n["stage"] for n in final["stage_notes"]] == \
        ["ingest", "comparer", "writer", "reviewer"]
    assert final["files"]["/REVIEW.md"]["content"] == "Citations check out."
    # `report` is whatever the last stage that declares one wrote
    assert final["report"] == "Citations check out."


# ── the flow ───────────────────────────────────────────────────────────────

def test_report_lands_in_parent_state(corpus, cfg):
    flow = build_flow(cfg, corpus, models=models())
    final = run_flow(flow, "compare them", {"recursion_limit": 60, "thread_id": "t-report"},
                     Renderer({"show_thinking": False}))

    body = final["files"]["/COMPARISON.md"]["content"]
    assert "Comparison" in body
    assert final["report"] == body
    assert final["folder"] == str(corpus.folder)


def test_ingest_puts_page_counts_in_state_but_not_the_text(corpus, cfg):
    """The corpus is megabytes of PDF text and must never reach a checkpoint."""
    flow = build_flow(cfg, corpus, models=models())
    final = run_flow(flow, "go", {"recursion_limit": 60, "thread_id": "t-ingest"},
                     Renderer({"show_thinking": False}))

    ingest = next(n for n in final["stage_notes"] if n["stage"] == "ingest")
    assert ingest["docs"] == {"alpha": 2, "beta": 3}
    assert "corpus" not in final
    assert all(not isinstance(v, Corpus) for v in final.values())


def test_comparer_output_matches_its_writes_globs(corpus, cfg):
    """/scratch.md is written by the agent but not claimed by `writes`, so it
    must not cross the stage boundary."""
    flow = build_flow(cfg, corpus, models=models())
    final = run_flow(flow, "go", {"recursion_limit": 60, "thread_id": "t-writes"},
                     Renderer({"show_thinking": False}))

    compare = next(n for n in final["stage_notes"] if n["stage"] == "comparer")
    assert compare["wrote"] == ["/handoff.md", "/notes/alpha.md", "/questions.md", "/survey.md"]
    assert "/scratch.md" not in final["files"]


def test_writer_receives_exactly_its_reads_and_nothing_more(corpus, cfg):
    """The writer's fresh conversation must carry the handoff files and no
    accumulated messages from the compare stage."""
    seen = {}

    class Recording(Scripted):
        def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
            seen.setdefault("files", set())
            seen.setdefault("first_human", messages[-1].content if messages else "")
            return super()._generate(messages, stop, run_manager, **kw)

    recorder = Recording(script=writer_script())
    flow = build_flow(cfg, corpus, models={"comparer": Scripted(script=comparer_script()),
                                           "writer": recorder})

    # Capture what the write node was handed by wrapping select at the seam.
    import doc_comparer.nodes as flowmod
    real_select = flowmod.select
    handed = []

    def spy(files, globs):
        out = real_select(files, globs)
        handed.append((tuple(sorted(files)), tuple(sorted(globs)), tuple(sorted(out))))
        return out

    flowmod.select = spy
    try:
        run_flow(flow, "go", {"recursion_limit": 60, "thread_id": "t-reads"},
                 Renderer({"show_thinking": False}))
    finally:
        flowmod.select = real_select

    writer_reads = cfg["agents"]["writer"]["reads"]
    given = next(out for _, globs, out in handed if tuple(sorted(writer_reads)) == globs)
    assert set(given) == {"/survey.md", "/questions.md", "/notes/alpha.md", "/handoff.md"}
    # the comparer's uncontracted scratch file never reaches the writer
    assert "/scratch.md" not in given

    # and the writer starts from a fresh message list, not the comparer's
    assert "This run" in seen["first_human"]


def test_resume_after_a_failed_write_does_not_rerun_compare(corpus, cfg):
    """The whole point of the graph: the compare stage read the PDFs and
    delegated to analysts. If the write stage dies, resuming must pick up from
    the checkpoint rather than paying for all of that again."""
    runs = {"comparer": 0}

    class Counting(Scripted):
        def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
            runs["comparer"] += 1
            return super()._generate(messages, stop, run_manager, **kw)

    class Exploding(Scripted):
        def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
            raise RuntimeError("write stage exploded")

    saver = MemorySaver()
    config = {"recursion_limit": 60, "configurable": {"thread_id": "t-resume"}}

    broken = build_flow(cfg, corpus, checkpointer=saver,
                        models={"comparer": Counting(script=comparer_script()),
                                "writer": Exploding(script=[])})
    with pytest.raises(RuntimeError, match="write stage exploded"):
        broken.invoke({"question": "go", "files": {}, "stage_notes": []}, config=config)

    calls_after_failure = runs["comparer"]
    assert calls_after_failure > 0, "compare stage never ran"

    # the compare stage's work survived the failure
    state = saver.get_tuple(config).checkpoint["channel_values"]
    assert "/handoff.md" in state["files"]

    # resume the SAME thread with a working writer; input=None continues from
    # the checkpoint instead of starting a new run
    fixed = build_flow(cfg, corpus, checkpointer=saver,
                       models={"comparer": Counting(script=comparer_script()),
                               "writer": Scripted(script=writer_script())})
    final = fixed.invoke(None, config=config)

    assert runs["comparer"] == calls_after_failure, "compare stage re-ran on resume"
    assert "/COMPARISON.md" in final["files"]
    assert [n["stage"] for n in final["stage_notes"]] == ["ingest", "comparer", "writer"]


# ── the renderer, now that the namespace gained a level ────────────────────

def test_renderer_banners_each_stage_and_keeps_todays_indent(corpus, cfg, capsys):
    flow = build_flow(cfg, corpus, models=models())
    renderer = Renderer({"show_thinking": True, "truncate": 150})
    run_flow(flow, "go", {"recursion_limit": 60, "thread_id": "t-render"}, renderer)
    out = capsys.readouterr().out

    # the banner is the node name, which is the role name flow.py wired
    assert "━━ COMPARER" in out and "━━ WRITER" in out
    # a stage agent renders flush left, where the single root agent used to
    assert "\n  ◆ list_documents()" in out
    assert "PLAN" in out and "Survey" in out


# ── mounted skills are an input to a stage, not its output ─────────────────

def test_the_mount_never_crosses_a_stage_boundary(corpus, cfg, capsys):
    """Skills are an input to a stage, not its work: they must not land in the
    checkpointed scratchpad, and must not be reported as files the agent made."""
    scripts = {
        "comparer": Scripted(script=[
            call("write_file", {"file_path": "/handoff.md", "content": "none"}, "1"),
            AIMessage(content="done")]),
        "writer": Scripted(script=[
            call("write_file", {"file_path": "/COMPARISON.md", "content": "# C"}, "2"),
            AIMessage(content="done")]),
    }
    flow = build_flow(cfg, corpus, models=scripts)
    final = run_flow(flow, "go", {"recursion_limit": 40, "thread_id": "t-skills"},
                     Renderer({"show_thinking": True, "truncate": 120}))

    assert not any(is_mounted(p) for p in final["files"]), sorted(final["files"])
    for note in final["stage_notes"]:
        assert not any(is_mounted(p) for p in note.get("wrote", []))
    assert "scratchpad created /skills/" not in capsys.readouterr().out


# ══ the review gates ═══════════════════════════════════════════════════════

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

def test_the_gate_pauses_after_the_comparer(corpus, gated_cfg):
    flow = build_flow(gated_cfg, corpus, models=scripted())
    payload = start(flow, "r-pause")

    assert payload is not None, "the flow ran past the gate instead of stopping"
    assert payload["stage"] == "comparer"
    # the writer has not run: no report, and the graph is sitting on the gate
    assert "/COMPARISON.md" not in flow.get_state(
        {"configurable": {"thread_id": "r-pause"}}).values["files"]


def test_the_payload_shows_what_the_stage_wrote(corpus, gated_cfg):
    flow = build_flow(gated_cfg, corpus, models=scripted())
    payload = start(flow, "r-shows")

    assert set(payload["files"]) == {"/survey.md", "/questions.md",
                                     "/notes/alpha.md", "/handoff.md"}
    assert payload["files"]["/questions.md"] == "Q1?"
    # the comparer's uncontracted scratch file is not the stage's output, so it
    # never crossed the boundary and is not the human's to review
    assert "/scratch.md" not in payload["files"]


def test_editable_is_exactly_what_the_next_stage_reads(corpus, gated_cfg):
    """Derived from the config, not written down: editing a file the writer will
    not read would be a change with no effect."""
    flow = build_flow(gated_cfg, corpus, models=scripted())
    payload = start(flow, "r-editable")

    writer_reads = {"/survey.md", "/questions.md", "/notes/alpha.md", "/handoff.md"}
    assert set(payload["editable"]) == writer_reads
    assert payload["editable"] == sorted(payload["editable"])


def test_the_last_gate_offers_its_own_output(corpus, gated_cfg):
    """review_report has no next stage, so the editable set falls back to the
    writer's own `writes`."""
    flow = build_flow(gated_cfg, corpus, models=scripted())
    start(flow, "r-last")
    resume(flow, "r-last", {"action": "approve"})
    payload = pending_review(flow, "r-last")

    assert payload["stage"] == "writer"
    assert payload["editable"] == ["/COMPARISON.md"]
    assert "Comparison" in payload["files"]["/COMPARISON.md"]


# ── approve ────────────────────────────────────────────────────────────────

def test_approve_runs_the_writer(corpus, gated_cfg):
    flow = build_flow(gated_cfg, corpus, models=scripted())
    start(flow, "r-approve")
    resume(flow, "r-approve", {"action": "approve"})
    final = resume(flow, "r-approve", {"action": "approve"})

    assert pending_review(flow, "r-approve") is None
    assert [n["stage"] for n in final["stage_notes"]] == ["ingest", "comparer", "writer"]
    assert "/COMPARISON.md" in final["files"]
    assert [r["action"] for r in final["reviews"]] == ["approve", "approve"]


# ── edit ───────────────────────────────────────────────────────────────────

def test_an_edit_reaches_the_writer(corpus, gated_cfg):
    """The point of editing at the gate: the next stage reads the human's text,
    not the agent's. Checked at the seam, where the writer is handed its files."""
    flow = build_flow(gated_cfg, corpus, models=scripted())
    start(flow, "r-edit")

    import doc_comparer.nodes as flowmod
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
    reads = tuple(sorted(gated_cfg["agents"]["writer"]["reads"]))
    given = [out for globs, out in handed if globs == reads][-1]
    assert given["/questions.md"]["content"] == "Q1? Rewritten by a human."
    # the untouched files keep the agent's text, and the edited entry keeps the
    # rest of its FileData rather than being replaced by a bare string
    assert given["/survey.md"]["content"] == "alpha p.1"
    assert given["/questions.md"]["encoding"] == "utf-8"

    state = flow.get_state({"configurable": {"thread_id": "r-edit"}}).values
    assert state["files"]["/questions.md"]["content"] == "Q1? Rewritten by a human."


def test_an_edit_does_not_count_as_a_revision(corpus, gated_cfg):
    """Approving with edits continues; only `revise` loops."""
    flow = build_flow(gated_cfg, corpus, models=scripted())
    start(flow, "r-edit-route")
    resume(flow, "r-edit-route", {"action": "approve", "files": {"/survey.md": "edited"}})

    assert pending_review(flow, "r-edit-route")["stage"] == "writer"


# ── revise ─────────────────────────────────────────────────────────────────

def test_revise_runs_the_stage_again_with_the_comments(corpus, gated_cfg):
    comparer = Conversations(script=comparer_script() * 2)
    comparer.turns = []
    flow = build_flow(gated_cfg, corpus, models=scripted(comparer=comparer))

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


def test_a_revising_stage_can_see_its_own_previous_output(corpus, gated_cfg):
    """`comparer` has `reads: []`. Without the seeding it would be asked to
    revise a draft it cannot read."""
    comparer = Conversations(script=comparer_script() * 2)
    comparer.turns = []
    flow = build_flow(gated_cfg, corpus, models=scripted(comparer=comparer))

    import doc_comparer.nodes as flowmod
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


def test_revise_then_approve_reaches_the_end(corpus, gated_cfg):
    comparer = Conversations(script=comparer_script() * 2)
    comparer.turns = []
    flow = build_flow(gated_cfg, corpus, models=scripted(comparer=comparer))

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

def test_disabled_review_is_the_old_linear_path(corpus, gated_cfg):
    """`review.enabled: false`. The gate nodes are still wired; they do nothing."""
    gated_cfg["review"] = {**gated_cfg["review"], "enabled": False}
    flow = build_flow(gated_cfg, corpus, models=scripted())
    final = run_flow(flow, "go", {"recursion_limit": 80, "thread_id": "r-off"},
                     Renderer({"show_thinking": False}))

    assert pending_review(flow, "r-off") is None
    assert [n["stage"] for n in final["stage_notes"]] == ["ingest", "comparer", "writer"]
    assert final.get("reviews", []) == []
