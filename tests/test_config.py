"""Config tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/test_config.py

The config arrives in pieces — config.yaml plus one directory per agent — and
has to leave as one merged dict of a fixed shape, because graph.py, the diagram
and the app all read that shape and nothing else. These cover the assembly, the
validation that catches a typo before a provider is contacted, tracing, and the
Azure rules a deployment name feeds.

Every test that depends on a deployment setting sets it with monkeypatch, so the
suite says the same thing whatever .env the developer happens to have.
"""

from __future__ import annotations

import os
import shutil

import pytest
import yaml

from doc_comparer.config import (
    AGENTS_DIR, CONFIG_PATH, _normalize, load_config, setup_langsmith,
)

from tests.test_skills import write_skill


@pytest.fixture(scope="module")
def cfg() -> dict:
    """The shipped config, loaded with a known provider — the suite must say the
    same thing whatever MODEL_PROVIDER the developer's .env sets."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_PROVIDER", "databricks")
        yield load_config()


# ── the merged shape ───────────────────────────────────────────────────────

def test_shipped_config_parses(cfg):
    # Four top-level keys and no more: nothing about the deployment is in here.
    assert set(cfg) == {"docs", "run", "review", "question", "agents"}
    # Each stage has its own prompt, loaded from its own prompt.md; subagents
    # hang off the agent that spawns them, read from its subagents/ directory.
    assert cfg["agents"]["comparer"]["system_prompt"].strip()
    subs = cfg["agents"]["comparer"]["subagents"]
    assert [s["name"] for s in subs] == ["doc-analyst"]
    for sub in subs:
        assert sub["description"].strip() and sub["system_prompt"].strip()
    assert cfg["agents"]["writer"]["subagents"] == []


def test_the_agent_directories_are_the_agents(cfg):
    """`agents:` is no longer written anywhere — it is the directory listing."""
    assert sorted(cfg["agents"]) == ["comparer", "writer"]
    assert sorted(d.name for d in AGENTS_DIR.iterdir()
                  if (d / "agent.yaml").is_file()) == ["comparer", "writer"]


def test_the_config_says_nothing_about_the_deployment(cfg):
    """Which provider, its credentials, its default model and tracing are all
    .env's business now — a value for any of them in here is the split leaking
    back."""
    text = CONFIG_PATH.read_text()
    for word in ("provider", "databricks", "azure", "endpoint", "langsmith"):
        assert word not in text.lower(), f"config.yaml still names {word}"


def test_bad_provider_is_rejected_at_load(monkeypatch):
    """A typo in MODEL_PROVIDER has to fail before anything is built, not at the
    first model call minutes into a paid run."""
    monkeypatch.setenv("MODEL_PROVIDER", "nonsense")
    with pytest.raises(ValueError, match=r"MODEL_PROVIDER must be one of"):
        load_config()


def test_an_unknown_provider_key_on_an_agent_is_rejected(tmp_path):
    """`azure:` is not a provider. Left unchecked it would silently fall back to
    the environment default, so it is rejected at load, naming the agent."""
    agents = tmp_path / "agents"
    shutil.copytree(AGENTS_DIR, agents)
    path = agents / "writer" / "agent.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["model"] = {"azure": "gpt-5-mini"}
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match=r"agents\.writer\.model names unknown providers: azure"):
        load_config(agents_dir=agents)


def test_a_missing_default_is_rejected_only_when_an_agent_needs_it(tmp_path, monkeypatch):
    """The fallback has to exist for whoever uses it. An agent that names its
    own model does not, so a tree where every agent does must still load with
    the variable unset — otherwise the check would forbid a valid deployment."""
    agents = tmp_path / "agents"
    shutil.copytree(AGENTS_DIR, agents)
    monkeypatch.setenv("MODEL_PROVIDER", "databricks")
    # Set empty, not deleted: load_dotenv(override=False) would fill a deleted
    # name back in from the developer's own .env and the test would prove nothing.
    monkeypatch.setenv("DATABRICKS_ENDPOINT", "")

    # every shipped agent names its own, so nothing needs the default
    assert load_config(agents_dir=agents)["agents"]["writer"]["model"]["databricks"]

    # strip one agent's block and the same load now names it, and the variable
    path = agents / "comparer" / "agent.yaml"
    spec = yaml.safe_load(path.read_text())
    del spec["model"]
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match=r"DATABRICKS_ENDPOINT is not set.*comparer"):
        load_config(agents_dir=agents)


def test_values_are_literal_not_substituted(tmp_path):
    """There is no ${VAR} expansion any more: a value is whatever the YAML says.
    Credentials were never in the YAML — the SDKs read them from os.environ."""
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["question"] = "${TEST_Q:-fallback-q}"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert load_config(p)["question"] == "${TEST_Q:-fallback-q}"


def test_the_task_prompt_comes_from_the_agent_yaml(cfg):
    """One file per agent fewer: `task:` is a block scalar in agent.yaml."""
    assert "delegate one" in cfg["agents"]["comparer"]["task_prompt"]
    assert "/COMPARISON.md" in cfg["agents"]["writer"]["task_prompt"]


# ── normalize ──────────────────────────────────────────────────────────────

def test_every_shipped_agent_names_a_model_for_both_providers(cfg):
    """Both stages state their model outright, one line per provider, so which
    model a stage runs on is readable in its own agent.yaml rather than inferred
    from the environment. The fallback for an agent that names none is still the
    mechanism — see the two tests below — it is just not what the tree ships."""
    for role in ("comparer", "writer"):
        assert set(cfg["agents"][role]["model"]) == {"databricks", "azure_openai"}
        assert all(cfg["agents"][role]["model"].values())


def test_an_agent_with_no_model_block_gets_an_empty_map():
    cfg = _normalize({
        "question": "q",
        "agents": {
            "comparer": {"system_prompt": "s", "task_prompt": "t"},
            "writer": {"system_prompt": "s", "task_prompt": "t",
                       "model": {"databricks": "cheap-ep"}},
        },
    })
    assert cfg["agents"]["comparer"]["model"] == {}
    assert cfg["agents"]["writer"]["model"] == {"databricks": "cheap-ep"}


def test_a_per_agent_name_wins_over_the_environment_default(monkeypatch):
    """No block, or no line for the active provider, and the agent gets the
    environment's default. A name for the active provider replaces it."""
    from doc_comparer.model import make_model

    monkeypatch.setenv("MODEL_PROVIDER", "databricks")
    monkeypatch.setenv("DATABRICKS_ENDPOINT", "default-ep")

    assert make_model({}).model == "default-ep"
    # a name for the OTHER provider is not this provider's business
    assert make_model({"azure_openai": "gpt-5-mini"}).model == "default-ep"
    assert make_model({"databricks": "cheap-ep"}).model == "cheap-ep"


def test_a_subagent_missing_a_required_key_is_rejected():
    with pytest.raises(ValueError, match=r"agents\.comparer\.subagents\[0\] missing"):
        _normalize({"question": "q",
                    "agents": {"comparer": {"system_prompt": "s", "task_prompt": "t",
                                            "subagents": [{"name": "helper"}]}}})


def test_an_agent_missing_its_prompt_is_rejected(tmp_path):
    """A half-written agent directory must name what it is missing, not fail
    somewhere inside deepagents with the role long out of scope."""
    agents = tmp_path / "agents"
    shutil.copytree(AGENTS_DIR, agents)
    path = agents / "writer" / "agent.yaml"
    spec = yaml.safe_load(path.read_text())
    del spec["task"]
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match=r"agents\.writer missing: task_prompt"):
        load_config(agents_dir=agents)


def test_agents_dir_relocates_the_agents_and_their_skills(tmp_path):
    """One injectable, not two: skills resolve inside an agent's own directory,
    so pointing the loader at a throwaway tree relocates the whole lot."""
    agents = tmp_path / "agents"
    shutil.copytree(AGENTS_DIR, agents)
    write_skill(agents / "writer" / "skills", "tmp-skill")
    path = agents / "writer" / "agent.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["skills"] = ["tmp-skill"]
    path.write_text(yaml.safe_dump(spec))

    assert load_config(agents_dir=agents)["agents"]["writer"]["skills"] == ["tmp-skill"]

    # and a name with no folder behind it is rejected, naming the path
    spec["skills"] = ["not-there"]
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match=r"agents\.writer: unknown skill 'not-there'"):
        load_config(agents_dir=agents)


# ── azure model rules ──────────────────────────────────────────────────────

@pytest.mark.parametrize("deployment,env_model,expect_name", [
    # Deployment names are arbitrary; only ones naming a known family are used.
    ("gpt-5",      "",   "gpt-5"),        # the common case: no extra config
    ("o4-mini",    "",   "o4-mini"),
    ("my-prod",    "o3", "o3"),           # optional AZURE_OPENAI_MODEL wins
    ("gpt-4o",     "",   None),
    ("prod-v2",    "",   None),           # must not leak into the request body
])
def test_azure_model_name(deployment, env_model, expect_name, monkeypatch):
    from doc_comparer.model import _azure_model_name

    monkeypatch.setenv("AZURE_OPENAI_MODEL", env_model)
    assert _azure_model_name(deployment).get("model") == expect_name


def test_no_sampling_params_are_sent(monkeypatch):
    """temperature and max_tokens are deliberately left at model defaults —
    an explicit temperature is rejected by reasoning models on both providers."""
    from langchain_core.messages import HumanMessage

    from doc_comparer.model import make_model

    monkeypatch.setenv("MODEL_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    body = make_model()._get_request_payload([HumanMessage("hi")])
    assert "temperature" not in body
    assert "max_tokens" not in body and "max_completion_tokens" not in body


# ── tracing ────────────────────────────────────────────────────────────────

def test_langsmith_is_off_unless_enabled(monkeypatch):
    monkeypatch.setenv("LANGSMITH_ENABLED", "false")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_dummy")
    assert setup_langsmith().startswith("off")
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_langsmith_enabled_without_a_key_says_so_rather_than_dying(monkeypatch):
    """The run continues untraced. A missing key must not take down a paid run
    that was otherwise fine."""
    monkeypatch.setenv("LANGSMITH_ENABLED", "true")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert setup_langsmith() == "off (LANGSMITH_API_KEY not set)"
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_langsmith_on_sets_the_env_langchain_reads(monkeypatch):
    """Nothing here imports langsmith: LangChain auto-instruments from these
    variables, which is what makes tracing a .env change and not a code one."""
    monkeypatch.setenv("LANGSMITH_ENABLED", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_dummy")
    monkeypatch.setenv("LANGSMITH_PROJECT", "some-project")
    assert setup_langsmith() == "on -> project some-project"
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "some-project"
