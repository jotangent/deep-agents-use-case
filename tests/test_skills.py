"""Skills tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/test_skills.py

Covers the library on disk, the per-owner mount, the config-time validation of
skill references, and — the ones that matter — that a granted skill actually
reaches the agent's system prompt, that an agent cannot see a skill granted only
to its subagent, and that the mount never crosses a stage boundary.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from langchain_core.messages import AIMessage

from doc_comparer import (
    Corpus, Renderer, build_agent, build_flow, load_config, load_library, mount,
    resolve, run, run_flow, skill_files,
)
from doc_comparer.config import _normalize
from doc_comparer.skills import SKILLS_DIR, is_mounted, source_path

from test_compare import Scripted, call

ROOT = Path(__file__).resolve().parent.parent


# ── fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def library() -> dict:
    return load_library(SKILLS_DIR)


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(ROOT / "agent_config.yaml")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Corpus:
    from pypdf import PdfWriter

    folder = tmp_path_factory.mktemp("skill-pdfs")
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    with open(folder / "alpha.pdf", "wb") as fh:
        writer.write(fh)
    return Corpus(folder, {})


def write_skill(folder: Path, name: str, description: str = "does a thing",
                body: str = "# Body\n\nInstructions.\n", frontmatter: str | None = None) -> Path:
    d = folder / name
    d.mkdir(parents=True, exist_ok=True)
    head = frontmatter if frontmatter is not None else f"name: {name}\ndescription: {description}"
    (d / "SKILL.md").write_text(f"---\n{head}\n---\n\n{body}", encoding="utf-8")
    return d


class Capturing(Scripted):
    """Scripted, but records the system prompt of every agent it is asked to
    speak for — including subagents, which get their own."""

    prompts: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
        self.prompts.append(str(messages[0].content) if messages else "")
        return super()._generate(messages, stop, run_manager, **kw)


# ── the library on disk ────────────────────────────────────────────────────

def test_shipped_skills_load(library):
    assert set(library) == {"comparison-report", "document-triage",
                            "evidence-citations", "handoff-notes"}
    for name, skill in library.items():
        assert skill.name == name == skill.folder.name
        assert skill.description.strip()
        assert skill.body.strip()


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
        assert agent["skills"], f"{role} has no skills — check agent_config.yaml"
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


def test_load_config_reads_skills_from_the_given_folder(tmp_path):
    """Points the loader at a throwaway library, which is also how a project
    reusing this pattern would relocate skills/."""
    write_skill(tmp_path / "lib", "tmp-skill")
    raw = yaml.safe_load((ROOT / "agent_config.yaml").read_text(encoding="utf-8"))
    raw["agents"]["writer"]["skills"] = ["tmp-skill"]
    raw["agents"]["comparer"]["skills"] = []
    raw["agents"]["comparer"]["subagents"][0]["skills"] = []
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    cfg = load_config(path, tmp_path / "lib")
    assert cfg["agents"]["writer"]["skills"] == ["tmp-skill"]
    with pytest.raises(ValueError, match="unknown skill"):
        load_config(ROOT / "agent_config.yaml", tmp_path / "lib")


# ── does the model actually see them ───────────────────────────────────────

def test_granted_skills_reach_the_system_prompt(corpus, cfg, library):
    """The whole point. A skill in the library and named in the YAML is worth
    nothing unless its description lands in the prompt with a path to read."""
    model = Capturing(script=[AIMessage(content="done")])
    model.prompts = []
    agent = build_agent(cfg, corpus, model=model, role="writer", library=library)
    run(agent, "go", {"recursion_limit": 10}, Renderer({"show_thinking": False}),
        files=skill_files(cfg, "writer", library))

    prompt = model.prompts[0]
    assert "## Skills System" in prompt
    for name in ("comparison-report", "evidence-citations"):
        assert f"**{name}**" in prompt
        assert f"/skills/writer/{name}/SKILL.md" in prompt


def test_a_subagents_skills_are_not_the_parents(corpus, cfg, library):
    """Both mounts live in the same state, so scoping is real only if each side
    is pointed at its own namespace."""
    model = Capturing(script=[
        call("task", {"description": "Read alpha", "subagent_type": "doc-analyst"}, "1"),
        AIMessage(content="analyst done"),
        AIMessage(content="comparer done"),
    ])
    model.prompts = []
    agent = build_agent(cfg, corpus, model=model, role="comparer", library=library)
    run(agent, "go", {"recursion_limit": 20}, Renderer({"show_thinking": False}),
        files=skill_files(cfg, "comparer", library))

    parent, sub = model.prompts[0], model.prompts[1]
    assert "/skills/comparer/handoff-notes/SKILL.md" in parent
    assert "evidence-citations" not in parent, "comparer was not granted it"
    assert "/skills/doc-analyst/evidence-citations/SKILL.md" in sub
    assert "handoff-notes" not in sub, "doc-analyst was not granted it"


def test_the_mount_never_crosses_a_stage_boundary(corpus, cfg, library, capsys):
    """Skills are an input to a stage, not its work: they must not land in the
    checkpointed scratchpad, and must not be reported as files the agent made."""
    models = {
        "comparer": Scripted(script=[
            call("write_file", {"file_path": "/handoff.md", "content": "none"}, "1"),
            AIMessage(content="done")]),
        "writer": Scripted(script=[
            call("write_file", {"file_path": "/COMPARISON.md", "content": "# C"}, "2"),
            AIMessage(content="done")]),
    }
    flow = build_flow(cfg, corpus, models=models, library=library)
    final = run_flow(flow, "go", {"recursion_limit": 40, "thread_id": "t-skills"},
                     Renderer({"show_thinking": True, "truncate": 120}))

    assert not any(is_mounted(p) for p in final["files"]), sorted(final["files"])
    for note in final["stage_notes"]:
        assert not any(is_mounted(p) for p in note.get("wrote", []))
    assert "scratchpad created /skills/" not in capsys.readouterr().out


def test_an_agent_without_skills_gets_no_skills_section(corpus, cfg, library):
    """`skills=None` rather than an empty source list — an empty one still
    prints a Skills System block telling the model to go create some."""
    bare = {**cfg, "agents": {**cfg["agents"],
                              "writer": {**cfg["agents"]["writer"], "skills": []}}}
    model = Capturing(script=[AIMessage(content="done")])
    model.prompts = []
    agent = build_agent(bare, corpus, model=model, role="writer", library=library)
    run(agent, "go", {"recursion_limit": 10}, Renderer({"show_thinking": False}))
    assert "## Skills System" not in model.prompts[0]
