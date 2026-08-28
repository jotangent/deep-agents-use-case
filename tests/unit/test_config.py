"""Config tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/unit/test_config.py

The config arrives in pieces — config.yaml plus one directory per agent — and
has to leave as one merged dict of a fixed shape, because graph.py, the diagram
and both front ends all read that shape and nothing else. These cover the
assembly, the ${VAR} substitution, the validation that catches a typo before a
provider is contacted, and the Azure rules the `model:` block feeds.
"""

from __future__ import annotations

import shutil

import pytest
import yaml

from doc_comparer import load_config
from doc_comparer.config import _normalize
from doc_comparer.paths import AGENTS_DIR, CONFIG_PATH

from tests.unit.test_skills import write_skill


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


# ── the merged shape ───────────────────────────────────────────────────────

def test_shipped_config_parses(cfg):
    assert cfg["model"]["provider"] in ("databricks", "azure_openai")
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


def test_both_providers_are_configured(cfg):
    """Switching provider must not require editing anything but one key."""
    assert cfg["model"]["databricks"]["endpoint"]
    assert cfg["model"]["azure_openai"]["deployment"]


def test_bad_provider_is_rejected(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["model"]["provider"] = "openai"
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="model.provider must be"):
        load_config(p)


def test_env_substitution(monkeypatch, tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["model"]["databricks"]["endpoint"] = "${TEST_EP:-fallback-ep}"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert load_config(p)["model"]["databricks"]["endpoint"] == "fallback-ep"
    monkeypatch.setenv("TEST_EP", "from-env")
    assert load_config(p)["model"]["databricks"]["endpoint"] == "from-env"


def test_env_substitution_reaches_an_agent_yaml(tmp_path, monkeypatch):
    """Substitution applies to every YAML file, not just the global one — an
    agent's model override is exactly where an endpoint name belongs."""
    agents = tmp_path / "agents"
    shutil.copytree(AGENTS_DIR, agents)
    spec = yaml.safe_load((agents / "writer" / "agent.yaml").read_text())
    spec["model"] = {"databricks": {"endpoint": "${TEST_WRITER_EP:-writer-ep}"}}
    (agents / "writer" / "agent.yaml").write_text(yaml.safe_dump(spec))

    cfg = load_config(agents_dir=agents)
    assert cfg["agents"]["writer"]["model"]["databricks"]["endpoint"] == "writer-ep"


# ── normalize ──────────────────────────────────────────────────────────────

def test_per_agent_model_override_falls_back_to_the_top_level_block():
    cfg = _normalize({
        "model": {"provider": "databricks", "databricks": {"endpoint": "shared-ep"}},
        "question": "q",
        "agents": {
            "comparer": {"system_prompt": "s", "task_prompt": "t"},
            "writer": {"system_prompt": "s", "task_prompt": "t",
                       "model": {"provider": "azure_openai"}},
        },
    })
    assert cfg["agents"]["comparer"]["model"]["provider"] == "databricks"
    assert cfg["agents"]["writer"]["model"]["provider"] == "azure_openai"
    # the override names only `provider`; the rest still comes from the top level
    assert cfg["agents"]["writer"]["model"]["databricks"]["endpoint"] == "shared-ep"


def test_a_subagent_missing_a_required_key_is_rejected():
    with pytest.raises(ValueError, match=r"agents\.comparer\.subagents\[0\] missing"):
        _normalize({"model": {"provider": "databricks"}, "question": "q",
                    "agents": {"comparer": {"system_prompt": "s", "task_prompt": "t",
                                            "subagents": [{"name": "helper"}]}}})


def test_an_agent_missing_its_prompt_is_rejected(tmp_path):
    """A half-written agent directory must name what it is missing, not fail
    somewhere inside deepagents with the role long out of scope."""
    agents = tmp_path / "agents"
    shutil.copytree(AGENTS_DIR, agents)
    (agents / "writer" / "task.md").unlink()
    with pytest.raises(ValueError, match=r"agents\.writer missing: task_prompt"):
        load_config(agents_dir=agents)


def test_load_config_reads_skills_from_the_given_folder(tmp_path):
    """Points the loader at a throwaway library and a throwaway agents tree,
    which is also how a project reusing this pattern would relocate them."""
    write_skill(tmp_path / "lib", "tmp-skill")
    agents = tmp_path / "agents"
    shutil.copytree(AGENTS_DIR, agents)
    for role, skills in (("comparer", []), ("writer", ["tmp-skill"])):
        path = agents / role / "agent.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["skills"] = skills
        path.write_text(yaml.safe_dump(spec))
    sub = agents / "comparer" / "subagents" / "doc_analyst" / "subagent.yaml"
    spec = yaml.safe_load(sub.read_text())
    spec["skills"] = []
    sub.write_text(yaml.safe_dump(spec))

    cfg = load_config(CONFIG_PATH, tmp_path / "lib", agents_dir=agents)
    assert cfg["agents"]["writer"]["skills"] == ["tmp-skill"]
    # and the shipped agents, whose skills are NOT in that library, are rejected
    with pytest.raises(ValueError, match="unknown skill"):
        load_config(CONFIG_PATH, tmp_path / "lib")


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
    from doc_comparer.harness.model import _azure_model_name

    assert _azure_model_name({"deployment": deployment, "model": model}).get("model") == expect_name


def test_no_sampling_params_are_sent(cfg, monkeypatch):
    """temperature and max_tokens are deliberately left at model defaults —
    an explicit temperature is rejected by reasoning models on both providers."""
    from langchain_core.messages import HumanMessage

    from doc_comparer.harness.model import make_model

    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    az = dict(cfg["model"], provider="azure_openai")
    body = make_model(az)._get_request_payload([HumanMessage("hi")])
    assert "temperature" not in body
    assert "max_tokens" not in body and "max_completion_tokens" not in body
