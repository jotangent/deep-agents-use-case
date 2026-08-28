"""Skills tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/unit/test_skills.py

Covers the library on disk — now merged from several roots, one per owner — the
per-owner mount, and the config-time validation of skill references. That a
granted skill actually reaches an agent's system prompt, and that an agent
cannot see a skill granted only to its subagent, are per-agent facts and live in
tests/agents/.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from doc_comparer import load_config, load_library, mount, resolve, skill_files
from doc_comparer.config import _normalize
from doc_comparer.harness.skills import is_mounted, source_path


@pytest.fixture(scope="module")
def library() -> dict:
    return load_library()


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


def write_skill(folder: Path, name: str, description: str = "does a thing",
                body: str = "# Body\n\nInstructions.\n", frontmatter: str | None = None) -> Path:
    d = folder / name
    d.mkdir(parents=True, exist_ok=True)
    head = frontmatter if frontmatter is not None else f"name: {name}\ndescription: {description}"
    (d / "SKILL.md").write_text(f"---\n{head}\n---\n\n{body}", encoding="utf-8")
    return d


# ── the library on disk ────────────────────────────────────────────────────

def test_shipped_skills_load(library):
    assert set(library) == {"comparison-report", "document-triage",
                            "evidence-citations", "handoff-notes"}
    for name, skill in library.items():
        assert skill.name == name == skill.folder.name
        assert skill.description.strip()
        assert skill.body.strip()


def test_a_skill_defined_in_two_roots_is_a_hard_error(tmp_path):
    """Ownership is the whole point of splitting the library per agent. Two
    roots defining `triage` differently, with one silently winning, is exactly
    the bug the split is supposed to make impossible."""
    write_skill(tmp_path / "a", "triage")
    write_skill(tmp_path / "b", "triage")
    with pytest.raises(ValueError, match="defined twice"):
        load_library([tmp_path / "a", tmp_path / "b"])


def test_skill_md_is_mounted_with_its_frontmatter(library):
    """SkillsMiddleware re-parses the frontmatter out of the mounted file to
    build the prompt's skill list. Mount a stripped body and every skill is
    silently skipped as 'no valid YAML frontmatter found'."""
    text = library["evidence-citations"].files["SKILL.md"]
    assert text.startswith("---\n")
    assert "name: evidence-citations" in text.split("---")[1]


def test_missing_skills_folder_is_not_an_error(tmp_path):
    assert load_library(tmp_path / "nope") == {}


def test_supporting_files_are_mounted_alongside(tmp_path):
    d = write_skill(tmp_path, "with-support")
    (d / "checklist.md").write_text("- one\n", encoding="utf-8")
    (d / "logo.png").write_bytes(b"\x89PNG not text")

    files = load_library(tmp_path)["with-support"].files
    assert files["checklist.md"] == "- one\n"
    assert "logo.png" not in files, "binary support files would only bloat state"


@pytest.mark.parametrize("frontmatter,message", [
    ("name: mismatch\ndescription: d", "does not match its folder"),
    ("name: good-skill", "needs both `name` and `description`"),
    ("name: Good_Skill\ndescription: d", "lowercase-with-hyphens"),
])
def test_bad_frontmatter_is_rejected_with_the_file_named(tmp_path, frontmatter, message):
    write_skill(tmp_path, "good-skill", frontmatter=frontmatter)
    with pytest.raises(ValueError, match=message):
        load_library(tmp_path)


def test_a_skill_without_frontmatter_is_rejected(tmp_path):
    d = tmp_path / "bare"
    d.mkdir()
    (d / "SKILL.md").write_text("# Just markdown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no YAML frontmatter"):
        load_library(tmp_path)


def test_resolve_names_the_alternatives(library):
    with pytest.raises(ValueError, match="unknown skill.*document-triage"):
        resolve(["not-a-skill"], library)
    assert [s.name for s in resolve(["handoff-notes"], library)] == ["handoff-notes"]


# ── the mount ──────────────────────────────────────────────────────────────

def test_mount_namespaces_by_owner(library):
    files = mount({"writer": resolve(["evidence-citations"], library),
                   "doc-analyst": resolve(["evidence-citations"], library)})
    assert set(files) == {"/skills/writer/evidence-citations/SKILL.md",
                          "/skills/doc-analyst/evidence-citations/SKILL.md"}
    assert all(is_mounted(p) for p in files)
    # the shape deepagents' state backend reads
    entry = files["/skills/writer/evidence-citations/SKILL.md"]
    assert entry["encoding"] == "utf-8" and entry["content"].startswith("---")


def test_source_path_is_the_owners_namespace():
    assert source_path("writer") == "/skills/writer/"


def test_skill_files_covers_the_roles_subagents(cfg, library):
    """A subagent inherits the parent's state, so whoever spawns it has to mount
    its skills — the subagent cannot mount anything itself."""
    files = skill_files(cfg, "comparer", library)
    assert set(files) == {
        "/skills/comparer/document-triage/SKILL.md",
        "/skills/comparer/handoff-notes/SKILL.md",
        "/skills/doc-analyst/document-triage/SKILL.md",
        "/skills/doc-analyst/evidence-citations/SKILL.md",
    }


def test_an_agent_with_no_skills_mounts_nothing(cfg, library):
    bare = {**cfg, "agents": {**cfg["agents"],
                              "writer": {**cfg["agents"]["writer"], "skills": []}}}
    assert skill_files(bare, "writer", library) == {}


# ── config-time validation ─────────────────────────────────────────────────

def test_shipped_config_only_names_skills_that_exist(cfg, library):
    for role, agent in cfg["agents"].items():
        assert agent["skills"], f"{role} has no skills — check its agent.yaml"
        resolve(agent["skills"], library)
        for sub in agent["subagents"]:
            resolve(sub["skills"], library)


def test_unknown_skill_on_an_agent_is_rejected_at_load(library):
    with pytest.raises(ValueError, match=r"agents\.comparer: unknown skill"):
        _normalize({"model": {"provider": "databricks"}, "question": "q",
                    "agents": {"comparer": {"system_prompt": "s", "task_prompt": "t",
                                            "skills": ["nope"]}}}, library)


def test_unknown_skill_on_a_subagent_is_rejected_at_load(library):
    with pytest.raises(ValueError,
                       match=r"agents\.comparer\.subagents\.helper: unknown skill"):
        _normalize({"model": {"provider": "databricks"}, "question": "q",
                    "agents": {"comparer": {
                        "system_prompt": "s", "task_prompt": "t",
                        "subagents": [{"name": "helper", "description": "d",
                                       "system_prompt": "s", "skills": ["nope"]}]}}},
                   library)


def test_skills_default_to_empty(library):
    cfg = _normalize({"model": {"provider": "databricks"}, "question": "q",
                      "agents": {"comparer": {
                          "system_prompt": "s", "task_prompt": "t",
                          "subagents": [{"name": "helper", "description": "d",
                                         "system_prompt": "s"}]}}},
                     library)
    assert cfg["agents"]["comparer"]["skills"] == []
    assert cfg["agents"]["comparer"]["subagents"][0]["skills"] == []
