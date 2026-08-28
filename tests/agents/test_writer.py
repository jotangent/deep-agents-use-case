"""What the `writer` agent is built with. No model, no provider, no network.

    pytest -q tests/agents/test_writer.py

The writer's job is to settle disputes against the sources, so the two things
worth asserting are that it still has the document tools to do it with, and that
the skills its agent.yaml grants actually arrive in its system prompt with a
path to read.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from doc_comparer import AGENTS, Corpus, Renderer, load_config, load_library, run, skill_files

from tests.helpers import Capturing, blank_corpus


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def library() -> dict:
    return load_library()


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Corpus:
    return Corpus(blank_corpus(tmp_path_factory.mktemp("writer-pdfs"),
                               (("alpha", 1),)), {})


def build(cfg, corpus, **kw):
    return AGENTS["writer"](cfg, corpus, **kw)


def test_writer_keeps_source_access(cfg):
    """Without read_document it cannot settle the disputes /handoff.md names."""
    assert "read_document" in cfg["agents"]["writer"]["system_prompt"]
    assert "search_documents" in cfg["agents"]["writer"]["system_prompt"]


def test_granted_skills_reach_the_system_prompt(corpus, cfg, library):
    """The whole point. A skill in the library and named in the YAML is worth
    nothing unless its description lands in the prompt with a path to read."""
    model = Capturing(script=[AIMessage(content="done")])
    model.prompts = []
    agent = build(cfg, corpus, model=model, library=library)
    run(agent, "go", {"recursion_limit": 10}, Renderer({"show_thinking": False}),
        files=skill_files(cfg, "writer", library))

    prompt = model.prompts[0]
    assert "## Skills System" in prompt
    for name in ("comparison-report", "evidence-citations"):
        assert f"**{name}**" in prompt
        assert f"/skills/writer/{name}/SKILL.md" in prompt


def test_an_agent_without_skills_gets_no_skills_section(corpus, cfg, library):
    """`skills=None` rather than an empty source list — an empty one still
    prints a Skills System block telling the model to go create some."""
    bare = {**cfg, "agents": {**cfg["agents"],
                              "writer": {**cfg["agents"]["writer"], "skills": []}}}
    model = Capturing(script=[AIMessage(content="done")])
    model.prompts = []
    agent = build(bare, corpus, model=model, library=library)
    run(agent, "go", {"recursion_limit": 10}, Renderer({"show_thinking": False}))
    assert "## Skills System" not in model.prompts[0]
