"""Tests. No model, no Databricks, no Azure, no network.

    pytest -q

Covers config validation, PDF extraction and page citations, tool error
handling, and one end-to-end run of the real graph with a scripted model.

Cannot cover: whether an endpoint responds, or whether a real model produces a
good comparison. Those need your workspace.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from doc_comparer import Corpus, Renderer, build_agent, load_config, make_doc_tools, run

ROOT = Path(__file__).resolve().parent.parent


# ── fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def corpus() -> Corpus:
    folder = ROOT / "docs"
    if not list(folder.glob("*.pdf")):
        pytest.skip("no PDFs in docs/ — drop a few there to run the corpus tests")
    return Corpus(folder, {"max_read_pages": 3, "max_results": 5})


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(ROOT / "agent_config.yaml")


class Scripted(BaseChatModel):
    """Replays a fixed list of AIMessages, ignoring input."""

    script: List[AIMessage] = []
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
        msg = self.script[min(self.i, len(self.script) - 1)]
        object.__setattr__(self, "i", self.i + 1)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name: str, args: dict, id_: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args,
                                              "id": id_, "type": "tool_call"}])


# ── config ─────────────────────────────────────────────────────────────────

def test_shipped_config_parses(cfg):
    assert cfg["model"]["provider"] in ("databricks", "azure_openai")
    # The single top-level system_prompt became one prompt per stage when the
    # agents moved into the graph; subagents hang off the agent that spawns them.
    assert cfg["agents"]["comparer"]["system_prompt"].strip()
    subs = cfg["agents"]["comparer"]["subagents"]
    assert [s["name"] for s in subs] == ["doc-analyst"]
    for sub in subs:
        assert sub["description"].strip() and sub["system_prompt"].strip()
    assert cfg["agents"]["writer"]["subagents"] == []


def test_both_providers_are_configured(cfg):
    """Switching provider must not require editing anything but one key."""
    assert cfg["model"]["databricks"]["endpoint"]
    assert cfg["model"]["azure_openai"]["deployment"]


def test_bad_provider_is_rejected(tmp_path):
    import yaml
    raw = yaml.safe_load((ROOT / "agent_config.yaml").read_text())
    raw["model"]["provider"] = "openai"
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="model.provider must be"):
        load_config(p)


def test_env_substitution(monkeypatch, tmp_path):
    import yaml
    raw = yaml.safe_load((ROOT / "agent_config.yaml").read_text())
    raw["model"]["databricks"]["endpoint"] = "${TEST_EP:-fallback-ep}"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert load_config(p)["model"]["databricks"]["endpoint"] == "fallback-ep"
    monkeypatch.setenv("TEST_EP", "from-env")
    assert load_config(p)["model"]["databricks"]["endpoint"] == "from-env"


# ── corpus ─────────────────────────────────────────────────────────────────

def test_documents_load_with_page_counts(corpus):
    assert corpus.docs
    listing = corpus.listing()
    for name, pages in corpus.docs.items():
        assert f"{name} — {len(pages)} pages" in listing


def test_read_emits_page_citations(corpus):
    name = next(iter(corpus.docs))
    out = corpus.read(name, 1, 1)
    assert f"--- {name} p.1 ---" in out
    assert "pages 1-1 of" in out


def test_read_truncates_and_says_how_to_continue(corpus):
    name = max(corpus.docs, key=lambda n: len(corpus.docs[n]))
    if len(corpus.docs[name]) <= 3:
        pytest.skip("no document long enough to truncate")
    out = corpus.read(name, 1, 0)
    assert "TRUNCATED at 3 pages" in out
    assert "start_page=4" in out
    assert "UNVERIFIED" in out


def test_read_past_end_is_explained_not_crashed(corpus):
    name = next(iter(corpus.docs))
    assert "past the end" in corpus.read(name, 9999)


def test_search_returns_doc_and_page(corpus):
    hits = corpus.search(r"\w+")
    assert " p." in hits.split("\n")[0]


def test_search_can_scope_to_one_document(corpus):
    if len(corpus.docs) < 2:
        pytest.skip("need 2+ documents")
    first, second = list(corpus.docs)[:2]
    out = corpus.search(r"\w+", name=first)
    assert second not in out


def test_empty_search_warns_against_concluding_absence(corpus):
    out = corpus.search("zzzznotpresentzzzz")
    assert "No matches" in out
    assert "try synonyms" in out


def test_unknown_document_lists_alternatives(corpus):
    with pytest.raises(ValueError, match="No document named"):
        corpus.resolve("does-not-exist")


def test_name_resolution_is_forgiving(corpus):
    name = next(iter(corpus.docs))
    assert corpus.resolve(name) == name
    assert corpus.resolve(f"{name}.pdf") == name
    assert corpus.resolve(name.lower()) == name


def test_empty_folder_is_reported_not_crashed(tmp_path):
    """main.py catches this and asks for another folder."""
    with pytest.raises(ValueError, match="No PDFs in"):
        Corpus(tmp_path, {})


def test_tools_return_errors_as_text_not_exceptions(corpus):
    tools = {t.name: t for t in make_doc_tools(corpus)}
    assert set(tools) == {"list_documents", "read_document", "search_documents"}
    assert tools["read_document"].invoke({"name": "nope"}).startswith("ERROR:")
    assert tools["search_documents"].invoke({"query": "(unclosed"}).startswith("ERROR:")


# ── the graph ──────────────────────────────────────────────────────────────

def test_write_todos_and_subagents_are_installed(corpus, cfg):
    """write_todos is opt-in via TodoListMiddleware — if someone drops it,
    planning silently disappears and the PLAN panel goes blank forever."""
    agent = build_agent(cfg, corpus, model=Scripted(script=[AIMessage(content="hi")]))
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
    agent = build_agent(cfg, corpus, model=Scripted(script=[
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
    agent = build_agent(cfg, corpus, model=Scripted(script=[
        call("write_todos", {"todos": [{"content": "hidden", "status": "pending"}]}, "1"),
        AIMessage(content="done"),
    ]))
    run(agent, "go", {"recursion_limit": 20}, Renderer({"show_thinking": False}))
    assert "hidden" not in capsys.readouterr().out


# ── azure model rules ──────────────────────────────────────────────────────

@pytest.mark.parametrize("deployment,model,expect_name", [
    # Deployment names are arbitrary; only ones naming a known family are used.
    ("gpt-5",      "",   "gpt-5"),        # the common case: no extra config
    ("o4-mini",    "",   "o4-mini"),
    ("my-prod",    "o3", "o3"),           # explicit AZURE_OPENAI_MODEL wins
    ("gpt-4o",     "",   None),
    ("prod-v2",    "",   None),           # must not leak into the request body
])
def test_azure_model_name(deployment, model, expect_name):
    from doc_comparer.agent import _azure_model_name

    assert _azure_model_name({"deployment": deployment, "model": model}).get("model") == expect_name


def test_no_sampling_params_are_sent(cfg, monkeypatch):
    """temperature and max_tokens are deliberately left at model defaults —
    an explicit temperature is rejected by reasoning models on both providers."""
    from langchain_core.messages import HumanMessage
    from doc_comparer.agent import make_model

    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    az = dict(cfg["model"], provider="azure_openai")
    body = make_model(az)._get_request_payload([HumanMessage("hi")])
    assert "temperature" not in body
    assert "max_tokens" not in body and "max_completion_tokens" not in body
