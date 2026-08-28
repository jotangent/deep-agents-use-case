"""What each agent is built with. No model, no provider, no network.

    pytest -q tests/test_agents.py

One `build_agent` assembles every agent from its directory, so what is worth
asserting is what that directory produced: the tools each agent got and the ones
it did NOT, that the comparer can delegate to `doc-analyst`, that the subagent
inherits the parent's tools rather than being given its own, that granted skills
reach the system prompt, and that each agent's skills are its own.

The two example tools are unit-tested here too, against a corpus with known page
text — that is where a tool's behaviour is cheapest to pin down.
"""

from __future__ import annotations

import re

import pytest
from langchain_core.messages import AIMessage

from doc_comparer.agent import build_agent
from doc_comparer.agents.comparer import tools as comparer_tools
from doc_comparer.agents.comparer.subagents.doc_analyst import tools as analyst_tools
from doc_comparer.agents.writer import tools as writer_tools
from doc_comparer.config import REPO_ROOT, load_config
from doc_comparer.corpus import Corpus
from doc_comparer.graph import run
from doc_comparer.renderer import Renderer
from doc_comparer.skills import skill_files

from tests.helpers import Binding, Capturing, Scripted, blank_corpus, call, text_corpus

# What graph.py does at the seam, done once here: the app owns the tools, and
# build_agent is handed a list it does not look inside.
TOOLS = {"comparer": comparer_tools, "writer": writer_tools}
SUBAGENTS = {"comparer": {"doc-analyst": analyst_tools}, "writer": {}}


def agent(role: str, cfg: dict, corpus, model):
    return build_agent(
        role, cfg, model=model,
        tools=TOOLS[role].make_tools(corpus),
        subagent_tools={n: m.make_tools(corpus)
                        for n, m in SUBAGENTS[role].items()})


def tool(corpus, role: str, name: str):
    return {t.name: t for t in TOOLS[role].make_tools(corpus)}[name]


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    folder = REPO_ROOT / "sample_docs"
    if not list(folder.glob("*.pdf")):
        pytest.skip("no PDFs in sample_docs/ — drop a few there to run the corpus tests")
    return Corpus(folder, {"max_read_pages": 3, "max_results": 5})


@pytest.fixture(scope="module")
def one_page(tmp_path_factory) -> Corpus:
    return Corpus(blank_corpus(tmp_path_factory.mktemp("agent-pdfs"), (("alpha", 1),)), {})


def tools_of(built) -> dict:
    return built.get_graph().nodes["tools"].data.tools_by_name


# ── what each agent is built with ──────────────────────────────────────────

def test_write_todos_and_subagents_are_installed(one_page, cfg):
    """write_todos is opt-in via TodoListMiddleware — if someone drops it,
    planning silently disappears and the PLAN panel goes blank forever."""
    tools = tools_of(agent("comparer", cfg, one_page,
                           Scripted(script=[AIMessage(content="hi")])))
    assert "write_todos" in tools, "TodoListMiddleware missing — no planning tool"
    assert "task" in tools
    for name in ("list_documents", "read_document", "search_documents"):
        assert name in tools
    for name in ("write_file", "read_file", "ls"):
        assert name in tools, "subagents need the scratchpad to write notes"
    assert "doc-analyst" in str(tools["task"].description)


def test_each_agent_gets_its_own_private_tools_and_not_the_others(one_page, cfg):
    """Each agent's tools.py is the whole of it: a tool one agent wraps must
    not turn up on another."""
    model = Scripted(script=[AIMessage(content="hi")])
    comparer = tools_of(agent("comparer", cfg, one_page, model))
    writer = tools_of(agent("writer", cfg, one_page, model))

    assert set(comparer) >= {"list_documents", "read_document",
                             "search_documents", "document_outline"}
    assert set(writer) >= {"read_document", "search_documents", "verify_quote",
                           "current_time"}

    assert "verify_quote" not in comparer
    assert "document_outline" not in writer
    # current_time dates the report, and only the writer writes one
    assert "current_time" not in comparer
    # deliberate: the writer's corpus is already in its prompt header, and not
    # having the tool is one fewer way for it to re-survey instead of writing
    assert "list_documents" not in writer


def test_the_subagent_inherits_the_parents_tools(one_page, cfg):
    """doc_analyst's make_tools returns [], so build_agent leaves `tools` out of
    its spec entirely and deepagents hands it the comparer's — the scratchpad it
    needs to write notes, and document_outline. A non-empty list would OVERRIDE
    that inheritance, which is the trap this test exists to catch."""
    model = Binding(script=[
        call("task", {"description": "Read alpha", "subagent_type": "doc-analyst"}, "1"),
        AIMessage(content="analyst done"),
        AIMessage(content="comparer done"),
    ])
    model.bound = []
    built = agent("comparer", cfg, one_page, model)
    run(built, "go", {"recursion_limit": 20}, Renderer({"show_thinking": False}))

    inherited = model.bound[-1]
    assert {"document_outline", "write_file", "read_document"} <= inherited
    assert "verify_quote" not in inherited


def test_end_to_end_with_scripted_model(corpus, cfg, capsys):
    name = next(iter(corpus.docs))
    built = agent("comparer", cfg, corpus, Scripted(script=[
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
    final = run(built, "compare them", {"recursion_limit": 50}, renderer)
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


def test_thinking_can_be_switched_off(one_page, cfg, capsys):
    built = agent("comparer", cfg, one_page, Scripted(script=[
        call("write_todos", {"todos": [{"content": "hidden", "status": "pending"}]}, "1"),
        AIMessage(content="done"),
    ]))
    run(built, "go", {"recursion_limit": 20}, Renderer({"show_thinking": False}))
    assert "hidden" not in capsys.readouterr().out


# ── the contract between them ──────────────────────────────────────────────

def test_comparer_does_not_write_the_report(cfg):
    """The prompt split is only real if the contract enforces it."""
    assert "/COMPARISON.md" not in cfg["agents"]["comparer"]["writes"]
    assert "/handoff.md" in cfg["agents"]["comparer"]["writes"]


def test_writer_keeps_source_access(cfg):
    """Without read_document it cannot settle the disputes /handoff.md names."""
    assert "read_document" in cfg["agents"]["writer"]["system_prompt"]
    assert "search_documents" in cfg["agents"]["writer"]["system_prompt"]


def test_subagents_belong_to_one_agent_not_a_shared_pool(cfg):
    """Each agent carries its own specs, read from its own subagents/ directory,
    so nothing is drawn by name from a pool and the writer cannot reach the
    comparer's analyst."""
    assert [s["name"] for s in cfg["agents"]["comparer"]["subagents"]] == ["doc-analyst"]
    assert cfg["agents"]["writer"]["subagents"] == []
    assert "subagents" not in cfg


# ── skills reach the prompt, and only their owner's ────────────────────────

def test_granted_skills_reach_the_system_prompt(one_page, cfg):
    """The whole point. A skill on disk and named in the YAML is worth nothing
    unless its description lands in the prompt with a path to read."""
    model = Capturing(script=[AIMessage(content="done")])
    model.prompts = []
    built = agent("writer", cfg, one_page, model)
    run(built, "go", {"recursion_limit": 10}, Renderer({"show_thinking": False}),
        files=skill_files(cfg, "writer"))

    prompt = model.prompts[0]
    assert "## Skills System" in prompt
    for name in ("comparison-report", "evidence-citations"):
        assert f"**{name}**" in prompt
        assert f"/skills/writer/{name}/SKILL.md" in prompt


def test_an_agent_without_skills_gets_no_skills_section(one_page, cfg):
    """`skills=None` rather than an empty source list — an empty one still
    prints a Skills System block telling the model to go create some."""
    bare = {**cfg, "agents": {**cfg["agents"],
                              "writer": {**cfg["agents"]["writer"], "skills": []}}}
    model = Capturing(script=[AIMessage(content="done")])
    model.prompts = []
    built = agent("writer", bare, one_page, model)
    run(built, "go", {"recursion_limit": 10}, Renderer({"show_thinking": False}))
    assert "## Skills System" not in model.prompts[0]


def test_a_subagents_skills_are_not_the_parents(one_page, cfg):
    """Both mounts live in the same state, so scoping is real only if each side
    is pointed at its own namespace."""
    model = Capturing(script=[
        call("task", {"description": "Read alpha", "subagent_type": "doc-analyst"}, "1"),
        AIMessage(content="analyst done"),
        AIMessage(content="comparer done"),
    ])
    model.prompts = []
    built = agent("comparer", cfg, one_page, model)
    run(built, "go", {"recursion_limit": 20}, Renderer({"show_thinking": False}),
        files=skill_files(cfg, "comparer"))

    parent, sub = model.prompts[0], model.prompts[1]
    assert "/skills/comparer/handoff-notes/SKILL.md" in parent
    assert "evidence-citations" not in parent, "comparer was not granted it"
    assert "/skills/doc-analyst/evidence-citations/SKILL.md" in sub
    assert "handoff-notes" not in sub, "doc-analyst was not granted it"


# ── the example tools ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def quotable(tmp_path_factory) -> Corpus:
    return text_corpus(tmp_path_factory.mktemp("tool-pdfs"), {
        "alpha": ["Systems SHALL be documented\nbefore deployment.",
                  "Nothing of interest here."],
        "beta": ["Systems SHALL be documented before deployment."],
    })


# -- verify_quote --

def test_verify_quote_confirms_a_quote_on_the_right_page(quotable):
    verify = tool(quotable, "writer", "verify_quote")
    out = verify.invoke({"name": "alpha", "page": 1, "text": "SHALL be documented"})
    assert out.startswith("OK") and "alpha p.1" in out


def test_verify_quote_names_the_page_it_is_actually_on(quotable):
    """The useful answer when a citation is wrong is the right page, not a no."""
    verify = tool(quotable, "writer", "verify_quote")
    out = verify.invoke({"name": "alpha", "page": 2, "text": "SHALL be documented"})
    assert out.startswith("NOT on p.2") and "alpha p.1" in out


def test_verify_quote_rejects_an_invented_quote(quotable):
    verify = tool(quotable, "writer", "verify_quote")
    out = verify.invoke({"name": "alpha", "page": 1, "text": "audited every quarter"})
    assert out.startswith("NOT FOUND")


def test_verify_quote_survives_a_line_break_mid_quote(quotable):
    """PDF extraction breaks lines wherever the page did. A correct quote must
    not fail because the source wrapped it."""
    verify = tool(quotable, "writer", "verify_quote")
    out = verify.invoke({"name": "alpha", "page": 1,
                         "text": "documented before deployment"})
    assert out.startswith("OK")


def test_verify_quote_returns_errors_as_text(quotable):
    verify = tool(quotable, "writer", "verify_quote")
    assert verify.invoke({"name": "nope", "page": 1, "text": "x"}).startswith("ERROR:")
    assert verify.invoke({"name": "alpha", "page": 9, "text": "x"}).startswith("ERROR:")


# -- the corpus wrappers --

def test_corpus_tools_return_errors_as_text_not_exceptions(quotable):
    """_guard is why a bad document name is a message the model can act on
    rather than an exception that kills the run."""
    for role in ("comparer", "writer"):
        assert tool(quotable, role, "read_document").invoke(
            {"name": "nope"}).startswith("ERROR:")
        assert tool(quotable, role, "search_documents").invoke(
            {"query": "(unclosed"}).startswith("ERROR:")


# -- document_outline --

def test_document_outline_finds_headings(tmp_path_factory):
    corpus = text_corpus(tmp_path_factory.mktemp("outline-pdfs"), {
        "alpha": ["1. Scope And Purpose\nThis section explains the scope.",
                  "2 Governance\nMore prose that ends with a full stop."],
    })
    outline = tool(corpus, "comparer", "document_outline")
    out = outline.invoke({"name": "alpha"})
    assert "p.1: 1. Scope And Purpose" in out
    assert "p.2: 2 Governance" in out
    assert "This section explains" not in out, "prose is not a heading"


def test_document_outline_says_so_when_there_are_none(tmp_path_factory):
    """A scanned PDF has no headings to find, and the model needs to be told to
    fall back rather than conclude the document is empty."""
    corpus = text_corpus(tmp_path_factory.mktemp("noheads-pdfs"),
                         {"alpha": ["just prose, all lower case and ending in a stop."]})
    outline = tool(corpus, "comparer", "document_outline")
    out = outline.invoke({"name": "alpha"})
    assert "No headings found" in out and "read_document" in out


def test_document_outline_returns_errors_as_text(quotable):
    outline = tool(quotable, "comparer", "document_outline")
    assert outline.invoke({"name": "nope"}).startswith("ERROR:")


# -- current_time --

def test_current_time_reads_the_clock(quotable):
    """The one tool that closes over nothing — it needs no corpus, which is why
    it is a plain module-level @tool rather than one built inside a factory."""
    now = tool(quotable, "writer", "current_time")
    assert re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", now.invoke({}))


def test_current_time_returns_a_bad_timezone_as_text(quotable):
    """Like the corpus tools: a message the model can act on, not an exception
    that kills the run."""
    now = tool(quotable, "writer", "current_time")
    assert now.invoke({"timezone": "Mars/Olympus_Mons"}).startswith("ERROR:")
