"""Skills — SKILL.md folders, mounted into an agent's scratchpad.

deepagents' SkillsMiddleware lists each mounted skill's name and description in
the system prompt and lets the agent `read_file` the body only when it decides
the skill applies: progressive disclosure, so a long procedure costs two lines
of context until it is actually needed.

Nothing here parses frontmatter — SkillsMiddleware re-parses it out of the
mounted file, so SKILL.md is mounted verbatim and all this module needs is the
folder name and the text. Skills resolve PER OWNER, against that owner's own
skills/ folder: an agent's under `agents/<role>/skills/`, a subagent's under
`agents/<role>/subagents/<dir>/skills/`. There is no merged library, so two
agents wanting the same skill keep two copies — the price of an agent directory
that lifts out whole.

Adding a skill: a folder in an owner's skills/ plus its name in that owner's
agent.yaml or subagent.yaml. No code.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from .config import AGENTS_DIR

MOUNT = "/skills"


def _file_data(content: str) -> dict:
    """A FileData entry in the shape deepagents' backends write and read."""
    now = datetime.now(UTC).isoformat()
    return {"content": content, "encoding": "utf-8",
            "created_at": now, "modified_at": now}


def skills_dir(role: str, agents_dir=AGENTS_DIR, sub_dir: str | None = None) -> Path:
    """Where one owner's skills live — its own folder, never a shared pool."""
    d = Path(agents_dir) / role
    return d / "subagents" / sub_dir / "skills" if sub_dir else d / "skills"


def read_skills(folder: Path, names: list[str]) -> dict[str, str]:
    """`{name: SKILL.md text}` for each named skill, read from `folder`.

    Raises with the path it looked in, so a typo in an agent.yaml surfaces at
    config-load time rather than minutes into a paid run.
    """
    out = {}
    for name in names:
        md = folder / name / "SKILL.md"
        if not md.is_file():
            raise ValueError(f"unknown skill {name!r}: no {md}")
        # Mounted verbatim, frontmatter included: SkillsMiddleware re-parses it
        # to build the prompt's skill list, and a stripped file is silently
        # skipped there as "no valid YAML frontmatter found".
        out[name] = md.read_text(encoding="utf-8")
    return out


def mount(owned: dict[str, dict[str, str]], mount_at: str = MOUNT) -> dict[str, dict]:
    """Skills as scratchpad files, one namespace per owner.

    `owned` maps an owner — an agent role or a subagent name — to the skills it
    was granted. The result is passed as an agent's `files` at invoke time and
    read back out by SkillsMiddleware through the state backend. Namespacing is
    what makes the grant per-agent rather than per-run: the writer's source is
    `/skills/writer/`, so it sees exactly the skills its agent.yaml names and
    none of the ones a subagent was given.
    """
    return {f"{mount_at}/{owner}/{name}/SKILL.md": _file_data(text)
            for owner, skills in owned.items()
            for name, text in skills.items()}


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


def skill_files(cfg: dict, role: str, agents_dir=AGENTS_DIR) -> dict:
    """The scratchpad files an agent must be invoked with for its skills to load.

    Covers the role AND every subagent it can spawn, because a subagent inherits
    the parent's state (minus its messages). Each owner gets its own namespace,
    so inheriting the files does not mean inheriting the grant.
    """
    a = cfg["agents"][role]
    dirs = a.get("subagent_dirs") or {}
    owned = {role: read_skills(skills_dir(role, agents_dir), a.get("skills") or [])}
    for sub in a["subagents"]:
        name = sub["name"]
        owned[name] = read_skills(
            skills_dir(role, agents_dir, dirs.get(name, name)), sub.get("skills") or [])
    return mount({o: s for o, s in owned.items() if s})
