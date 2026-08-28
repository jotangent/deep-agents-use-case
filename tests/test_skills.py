"""Skills tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/test_skills.py

Skills resolve per owner, against that owner's own skills/ folder — there is no
merged library. These cover that lookup, the per-owner mount, and the
config-time validation of skill references. That a granted skill actually
reaches an agent's system prompt, and that an agent cannot see a skill granted
only to its subagent, are per-agent facts and live in tests/agents/.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from doc_comparer.config import AGENTS_DIR, _normalize, load_config
from doc_comparer.skills import (
    is_mounted, mount, read_skills, skill_files, skills_dir, source_path,
)


@pytest.fixture(scope="module")
def cfg() -> dict:
    """Loaded with a known provider — nothing here depends on which, but
    load_config validates MODEL_PROVIDER and the developer's .env sets it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_PROVIDER", "databricks")
        yield load_config()


def write_skill(folder: Path, name: str, description: str = "does a thing",
                body: str = "# Body\n\nInstructions.\n") -> Path:
    d = folder / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}", encoding="utf-8")
    return d


# ── where an owner's skills live ───────────────────────────────────────────

def test_an_agents_skills_are_in_its_own_folder():
    assert skills_dir("writer") == AGENTS_DIR / "writer" / "skills"


def test_a_subagents_skills_are_under_the_agent_that_spawns_it():
    assert skills_dir("comparer", AGENTS_DIR, "doc_analyst") == \
        AGENTS_DIR / "comparer" / "subagents" / "doc_analyst" / "skills"


def test_read_skills_names_the_path_it_looked_in(tmp_path):
    """A typo in an agent.yaml has to say where the folder should have been."""
    with pytest.raises(ValueError, match=r"unknown skill 'nope'.*nope/SKILL.md"):
        read_skills(tmp_path, ["nope"])
    assert read_skills(tmp_path, []) == {}


def test_skill_md_is_read_verbatim_with_its_frontmatter(tmp_path):
    """SkillsMiddleware re-parses the frontmatter out of the mounted file to
    build the prompt's skill list. Mount a stripped body and every skill is
    silently skipped as 'no valid YAML frontmatter found'."""
    write_skill(tmp_path, "thing")
    text = read_skills(tmp_path, ["thing"])["thing"]
    assert text.startswith("---\n")
    assert "name: thing" in text.split("---")[1]


# ── the mount ──────────────────────────────────────────────────────────────

def test_mount_namespaces_by_owner(tmp_path):
    write_skill(tmp_path, "evidence-citations")
    skills = read_skills(tmp_path, ["evidence-citations"])
    files = mount({"writer": skills, "doc-analyst": skills})

    assert set(files) == {"/skills/writer/evidence-citations/SKILL.md",
                          "/skills/doc-analyst/evidence-citations/SKILL.md"}
    assert all(is_mounted(p) for p in files)
    # the shape deepagents' state backend reads
    entry = files["/skills/writer/evidence-citations/SKILL.md"]
    assert entry["encoding"] == "utf-8" and entry["content"].startswith("---")


def test_source_path_is_the_owners_namespace():
    assert source_path("writer") == "/skills/writer/"


def test_skill_files_covers_the_roles_subagents(cfg):
    """A subagent inherits the parent's state, so whoever spawns it has to mount
    its skills — the subagent cannot mount anything itself."""
    assert set(skill_files(cfg, "comparer")) == {
        "/skills/comparer/document-triage/SKILL.md",
        "/skills/comparer/handoff-notes/SKILL.md",
        "/skills/doc-analyst/document-triage/SKILL.md",
        "/skills/doc-analyst/evidence-citations/SKILL.md",
    }


def test_skill_files_follows_the_subagents_directory_name(cfg):
    """The spec name is `doc-analyst`; its folder is `doc_analyst`. The mapping
    is recorded on the agent at config-load time, and only the loader uses it."""
    assert cfg["agents"]["comparer"]["subagent_dirs"] == {"doc-analyst": "doc_analyst"}
    assert "subagent_dirs" not in cfg["agents"]["comparer"]["subagents"][0]


def test_an_agent_with_no_skills_mounts_nothing(cfg):
    bare = {**cfg, "agents": {**cfg["agents"],
                              "writer": {**cfg["agents"]["writer"], "skills": []}}}
    assert skill_files(bare, "writer") == {}


# ── config-time validation ─────────────────────────────────────────────────

def test_shipped_config_only_names_skills_that_exist(cfg):
    for role, agent in cfg["agents"].items():
        assert agent["skills"], f"{role} has no skills — check its agent.yaml"
        read_skills(skills_dir(role), agent["skills"])
        for sub in agent["subagents"]:
            dirs = agent["subagent_dirs"]
            read_skills(skills_dir(role, AGENTS_DIR, dirs[sub["name"]]), sub["skills"])


def test_unknown_skill_on_an_agent_is_rejected_at_load():
    with pytest.raises(ValueError, match=r"agents\.comparer: unknown skill"):
        _normalize({"question": "q",
                    "agents": {"comparer": {"system_prompt": "s", "task_prompt": "t",
                                            "skills": ["nope"]}}})


def test_unknown_skill_on_a_subagent_is_rejected_at_load():
    with pytest.raises(ValueError,
                       match=r"agents\.comparer\.subagents\.helper: unknown skill"):
        _normalize({"question": "q",
                    "agents": {"comparer": {
                        "system_prompt": "s", "task_prompt": "t",
                        "subagents": [{"name": "helper", "description": "d",
                                       "system_prompt": "s", "skills": ["nope"]}]}}})


def test_skills_default_to_empty():
    cfg = _normalize({"question": "q",
                      "agents": {"comparer": {
                          "system_prompt": "s", "task_prompt": "t",
                          "subagents": [{"name": "helper", "description": "d",
                                         "system_prompt": "s"}]}}})
    assert cfg["agents"]["comparer"]["skills"] == []
    assert cfg["agents"]["comparer"]["subagents"][0]["skills"] == []
