"""What the `comparer` agent is built with. No model, no provider, no network.

    pytest -q tests/agents/test_comparer.py

Everything this agent is lives in one directory, so everything worth asserting
about it lives in one file: that it is handed the tools and the planning
middleware it needs, that it can delegate to `doc-analyst`, that its subagent's
skills are its subagent's alone, and that its `writes` contract keeps it out of
the report.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from doc_comparer import AGENTS, Corpus, Renderer, load_config, load_library, run, skill_files
from doc_comparer.config import REPO_ROOT

from tests.helpers import Capturing, Scripted, blank_corpus, call


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def library() -> dict:
    return load_library()


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    folder = REPO_ROOT / "docs"
    if not list(folder.glob("*.pdf")):
        pytest.skip("no PDFs in docs/ — drop a few there to run the corpus tests")
    return Corpus(folder, {"max_read_pages": 3, "max_results": 5})


@pytest.fixture(scope="module")
def one_page_corpus(tmp_path_factory) -> Corpus:
    return Corpus(blank_corpus(tmp_path_factory.mktemp("comparer-pdfs"),
                               (("alpha", 1),)), {})


def build(cfg, corpus, **kw):
    return AGENTS["comparer"](cfg, corpus, **kw)


# ── what it is built with ──────────────────────────────────────────────────

def test_write_todos_and_subagents_are_installed(corpus, cfg):
    """write_todos is opt-in via TodoListMiddleware — if someone drops it,
    planning silently disappears and the PLAN panel goes blank forever."""
    agent = build(cfg, corpus, model=Scripted(script=[AIMessage(content="hi")]))
    tools = agent.get_graph().nodes["tools"].data.tools_by_name
    assert "write_todos" in tools, "TodoListMiddleware missing — no planning tool"
    assert "task" in tools
    for name in ("list_documents", "read_document", "search_documents"):
        assert name in tools
    for name in ("write_file", "read_file", "ls"):
        assert name in tools, "subagents need the scratchpad to write notes"
    assert "doc-analyst" in str(tools["task"].description)


def test_end_to_end_with_scripted_model(corpus, cfg, capsys):
    name = next(iter(corpus.docs))
    agent = build(cfg, corpus, model=Scripted(script=[
        call("write_todos", {"todos": [
            {"content": "Survey documents", "status": "in_progress"},
            {"content": "Write comparison", "status": "pending"}]}, "1"),
        call("list_documents", {}, "2"),
        call("read_document", {"name": name, "start_page": 1, "end_page": 1}, "3"),
        call("read_document", {"name": "no-such-doc"}, "4"),          # must error, not crash
        call("write_file", {"file_path": "/survey.md", "content": f"{name} p.1"}, "5"),
        call("write_todos", {"todos": [
            {"content": "Survey documents", "status": "completed"},
            {"content": "Write comparison", "status": "in_progress"}]}, "6"),
        call("write_file", {"file_path": "/COMPARISON.md",
                            "content": f"# Comparison\nEvidence: {name} p.1"}, "7"),
        AIMessage(content="Done. /COMPARISON.md written."),
    ]))

    renderer = Renderer({"show_thinking": True, "truncate": 150})
    final = run(agent, "compare them", {"recursion_limit": 50}, renderer)
    out = capsys.readouterr().out

    files = final.get("files") or {}
    assert "/COMPARISON.md" in files and "/survey.md" in files
    body = files["/COMPARISON.md"]
    assert "Comparison" in (body["content"] if isinstance(body, dict) else body)

    assert "PLAN" in out and "Survey documents" in out
    assert "◐" in out and "●" in out              # plan transitions visible
    assert "list_documents" in out
    assert "scratchpad created" in out
    assert "✗ read_document" in out               # bad doc surfaced as an error line
    assert renderer.stats["errors"] == 1
    assert renderer.stats["tools"] >= 5


def test_thinking_can_be_switched_off(corpus, cfg, capsys):
    agent = build(cfg, corpus, model=Scripted(script=[
        call("write_todos", {"todos": [{"content": "hidden", "status": "pending"}]}, "1"),
        AIMessage(content="done"),
    ]))
    run(agent, "go", {"recursion_limit": 20}, Renderer({"show_thinking": False}))
    assert "hidden" not in capsys.readouterr().out


# ── its contract ───────────────────────────────────────────────────────────

def test_comparer_does_not_write_the_report(cfg):
    """The prompt split is only real if the contract enforces it."""
    assert "/COMPARISON.md" not in cfg["agents"]["comparer"]["writes"]
    assert "/handoff.md" in cfg["agents"]["comparer"]["writes"]


def test_subagents_belong_to_one_agent_not_a_shared_pool(cfg):
    """Each agent carries its own specs, read from its own subagents/ directory,
    so nothing is drawn by name from a pool and the writer cannot reach the
    comparer's analyst."""
    assert [s["name"] for s in cfg["agents"]["comparer"]["subagents"]] == ["doc-analyst"]
    assert cfg["agents"]["writer"]["subagents"] == []
    assert "subagents" not in cfg


# ── what its subagent can see ──────────────────────────────────────────────

def test_a_subagents_skills_are_not_the_parents(one_page_corpus, cfg, library):
    """Both mounts live in the same state, so scoping is real only if each side
    is pointed at its own namespace."""
    model = Capturing(script=[
        call("task", {"description": "Read alpha", "subagent_type": "doc-analyst"}, "1"),
        AIMessage(content="analyst done"),
        AIMessage(content="comparer done"),
    ])
    model.prompts = []
    agent = build(cfg, one_page_corpus, model=model, library=library)
    run(agent, "go", {"recursion_limit": 20}, Renderer({"show_thinking": False}),
        files=skill_files(cfg, "comparer", library))

    parent, sub = model.prompts[0], model.prompts[1]
    assert "/skills/comparer/handoff-notes/SKILL.md" in parent
    assert "evidence-citations" not in parent, "comparer was not granted it"
    assert "/skills/doc-analyst/evidence-citations/SKILL.md" in sub
    assert "handoff-notes" not in sub, "doc-analyst was not granted it"
