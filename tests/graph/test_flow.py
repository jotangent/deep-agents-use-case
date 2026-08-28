"""Flow tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/graph/test_flow.py

Covers the reducer that merges the scratchpad across stages, the reads/writes
contract between stages, and — the one that matters — resuming a failed run
without re-running the compare stage. The review gates are off throughout; they
have their own file.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from doc_comparer import (
    AGENTS, Corpus, FlowState, Renderer, build_flow, file_merge, load_config,
    load_library, make_doc_tools, run_flow, select, stage_names,
)
from doc_comparer.graph import deep_node, ingest_node
from doc_comparer.harness.skills import is_mounted

from tests.helpers import (
    Scripted, blank_corpus, call, comparer_script, f, models, writer_script,
)


# ── fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Corpus:
    return Corpus(blank_corpus(tmp_path_factory.mktemp("pdfs")), {})


@pytest.fixture(scope="module")
def library() -> dict:
    return load_library()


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

def test_shipped_config_has_both_stages(cfg):
    assert set(cfg["agents"]) == {"comparer", "writer"}
    for role, a in cfg["agents"].items():
        assert a["system_prompt"].strip() and a["task_prompt"].strip()
        assert a["model"]["provider"] == cfg["model"]["provider"]



# ── the graph is what flow.py wires, not what the config says ──────────────

def test_stage_names_are_the_graphs_nodes(corpus, cfg):
    assert stage_names() == ["ingest", "comparer", "writer"]
    nodes = build_flow(cfg, corpus, models=models()).get_graph().nodes
    assert set(stage_names()) <= set(nodes)


def build_reviewer(cfg, corpus, *, model=None, library=None):
    """What a new `agents/reviewer/__init__.py` would expose — the same `build`
    signature every agent has, which is the whole reason `deep_node` can stay
    generic."""
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    a = cfg["agents"]["reviewer"]
    return create_deep_agent(model=model, tools=make_doc_tools(corpus),
                             system_prompt=a["system_prompt"],
                             middleware=[TodoListMiddleware()], name="reviewer")


def test_adding_a_stage_is_a_node_and_an_edge(corpus, cfg, monkeypatch):
    """A third stage is a directory under agents/ exposing `build`, one line in
    registry.py, and a node and an edge in graph.py — nothing else. This does
    exactly those three things by hand to prove it."""
    monkeypatch.setitem(AGENTS, "reviewer", build_reviewer)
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
    import doc_comparer.graph as flowmod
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

def test_the_mount_never_crosses_a_stage_boundary(corpus, cfg, library, capsys):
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
    flow = build_flow(cfg, corpus, models=scripts, library=library)
    final = run_flow(flow, "go", {"recursion_limit": 40, "thread_id": "t-skills"},
                     Renderer({"show_thinking": True, "truncate": 120}))

    assert not any(is_mounted(p) for p in final["files"]), sorted(final["files"])
    for note in final["stage_notes"]:
        assert not any(is_mounted(p) for p in note.get("wrote", []))
    assert "scratchpad created /skills/" not in capsys.readouterr().out
