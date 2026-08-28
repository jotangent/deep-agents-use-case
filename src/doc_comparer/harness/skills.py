"""The skills library — a folder of SKILL.md files, mounted into a scratchpad.

A skill is a folder holding a SKILL.md with YAML frontmatter (`name`,
`description`) and any supporting files. deepagents' SkillsMiddleware lists the
name and description of every skill in the system prompt and lets the agent
`read_file` the body only when it decides the skill applies — progressive
disclosure, so a long procedure costs two lines of context until it is needed.

    agents/writer/skills/
      comparison-report/
        SKILL.md            <- frontmatter + the instructions
        checklist.md        <- optional supporting file, read on demand

A skill lives with the agent that uses it. It moves to shared/skills/ only when
a SECOND agent package needs it — which is why `load_library` takes a list of
roots and merges them, and why the same name appearing in two roots is an error
rather than a silent shadow.

Skills live on disk but agents read them through the scratchpad, because that is
the backend deepagents gives a state-backed agent. `mount()` turns Skill objects
into the `files` entries an agent is invoked with, namespaced by who is allowed
to see them:

    /skills/<owner>/<skill-name>/SKILL.md

`<owner>` is an agent role or a subagent name. Namespacing is what makes the
grant per-agent rather than per-run: the writer's source is
`/skills/writer/`, so it sees exactly the skills its agent.yaml names and none
of the ones a subagent was given.

Adding a skill is a folder in an agent's skills/ plus its name in that
agent's agent.yaml. No code.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from ..paths import AGENTS_DIR, SHARED_SKILLS_DIR

MOUNT = "/skills"

# Supporting files are mounted alongside SKILL.md, so a skill can ship a
# checklist or a template. Anything larger, or anything that is not text, would
# only bloat the state — skills are instructions, not data.
MAX_SUPPORT_BYTES = 64_000
SUPPORT_SUFFIXES = {".md", ".txt", ".yaml", ".yml", ".json", ".csv", ".py"}

_FRONTMATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*\n?(.*)\Z", re.DOTALL)
_NAME = re.compile(r"\A[a-z0-9]+(?:-[a-z0-9]+)*\Z")


@dataclass(frozen=True)
class Skill:
    """One skill folder, read into memory. Pure: no model, no network."""

    name: str
    description: str
    folder: Path
    files: dict[str, str]  # path relative to the skill folder -> text
    body: str              # SKILL.md with the frontmatter stripped


def _file_data(content: str) -> dict:
    """A FileData entry in the shape deepagents' backends write and read."""
    now = datetime.now(UTC).isoformat()
    return {"content": content, "encoding": "utf-8",
            "created_at": now, "modified_at": now}


def _read_skill(folder: Path) -> Skill:
    """Parse one skill folder. Raises ValueError with the folder named."""
    md = folder / "SKILL.md"
    text = md.read_text(encoding="utf-8")

    m = _FRONTMATTER.match(text)
    if not m:
        raise ValueError(f"{md} has no YAML frontmatter (--- name/description ---)")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"{md} frontmatter is not valid YAML: {e}") from e
    if not isinstance(meta, dict):
        raise ValueError(f"{md} frontmatter must be a mapping")

    name = str(meta.get("name") or "").strip()
    description = str(meta.get("description") or "").strip()
    if not name or not description:
        raise ValueError(f"{md} frontmatter needs both `name` and `description`")
    if not _NAME.match(name):
        raise ValueError(f"{md}: skill name {name!r} must be lowercase-with-hyphens")
    # The name in the frontmatter is what an agent.yaml references; if it
    # drifts from the folder name, a config naming either one looks correct and
    # only one of them works.
    if name != folder.name:
        raise ValueError(f"{md}: name {name!r} does not match its folder {folder.name!r}")

    # SKILL.md is mounted verbatim, frontmatter included: SkillsMiddleware
    # re-parses it out of the backend to build the prompt's skill list, and a
    # stripped file is skipped there as "no valid YAML frontmatter found".
    files = {"SKILL.md": text}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name == "SKILL.md":
            continue
        if path.suffix.lower() not in SUPPORT_SUFFIXES:
            continue
        if path.stat().st_size > MAX_SUPPORT_BYTES:
            continue
        files[path.relative_to(folder).as_posix()] = path.read_text(encoding="utf-8")

    return Skill(name=name, description=description, folder=folder, files=files,
                 body=m.group(2).lstrip("\n"))


def default_roots() -> list[Path]:
    """Every place a skill can live: shared first, then each owner's own.

    Ordering is only for readable error messages — a name found twice is an
    error, not a precedence rule, so nothing here depends on which root wins.
    """
    return [SHARED_SKILLS_DIR,
            *sorted(AGENTS_DIR.glob("*/skills")),
            *sorted(AGENTS_DIR.glob("*/subagents/*/skills"))]


def load_library(roots: Sequence[Path] | Path | None = None) -> dict[str, Skill]:
    """Every skill under `roots`, keyed by name.

    A missing root is not an error — an agent with no skills of its own still
    has the folder, and a project with no skills yet is a valid project. A name
    defined in two roots IS an error, naming both: silent shadowing is the exact
    bug that owning a skill per agent is supposed to make impossible.
    """
    if roots is None:
        roots = default_roots()
    elif isinstance(roots, (str, Path)):
        roots = [Path(roots)]

    library: dict[str, Skill] = {}
    origin: dict[str, Path] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if not (d / "SKILL.md").is_file():
                continue
            skill = _read_skill(d)
            if skill.name in library:
                raise ValueError(f"skill {skill.name!r} is defined twice: "
                                 f"{origin[skill.name]} and {d}")
            library[skill.name], origin[skill.name] = skill, d
    return library


def resolve(names: list[str], library: dict[str, Skill]) -> list[Skill]:
    """Look names up, failing loudly. Called at config-load time so a typo in an
    agent.yaml surfaces before a provider is ever contacted."""
    missing = [n for n in names if n not in library]
    if missing:
        available = ", ".join(sorted(library)) or "(none — no skills/ folder has any)"
        raise ValueError(f"unknown skill(s): {', '.join(missing)}. Available: {available}")
    return [library[n] for n in names]


def mount(owned: dict[str, list[Skill]], mount_at: str = MOUNT) -> dict[str, dict]:
    """Skills as scratchpad files, one namespace per owner.

    `owned` maps an owner — an agent role or a subagent name — to the skills it
    was granted. The result is passed as an agent's `files` at invoke time and
    read back out by SkillsMiddleware through the state backend.
    """
    files: dict[str, dict] = {}
    for owner, skills in owned.items():
        for skill in skills:
            for rel, text in skill.files.items():
                files[f"{mount_at}/{owner}/{skill.name}/{rel}"] = _file_data(text)
    return files


def source_path(owner: str, mount_at: str = MOUNT) -> str:
    """The `skills=` source an agent is built with — one owner's namespace.

    Trailing slash: SkillsMiddleware lists this path in the system prompt as
    where skills live, and a bare directory reads better than a path fragment.
    """
    return f"{mount_at}/{owner}/"


def is_mounted(path: str, mount_at: str = MOUNT) -> bool:
    """Whether a scratchpad path is a mounted skill rather than agent work.

    The mount is an input to a stage, not output: it must not be reported as a
    file the agent created, and must not cross a stage boundary.
    """
    return path.startswith(f"{mount_at}/")
