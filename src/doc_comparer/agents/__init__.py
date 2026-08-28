"""One directory per agent, each with the same file set.

    agents/<name>/
      __init__.py     build(cfg, corpus, *, model, library) -> compiled agent
      agent.yaml      reads/writes globs, skills, subagent directories
      prompt.md       the system prompt
      task.md         the task prompt the stage is invoked with
      tools.py        TOOLS — this agent's private tools
      middleware.py   MIDDLEWARE — this agent's private middleware
      skills/         skills only this agent uses
      subagents/      one directory per subagent it can spawn

Every one of those exists for every agent whether or not it is used, because a
missing file must never be how you learn an agent has no tools. An empty
`TOOLS: list = []` is the answer; an absent tools.py is a question.

This module holds only what all of them share: `skill_files`, which mounts an
agent's skills, and `AGENTS` in registry.py, which is how the graph reaches them.
"""

from __future__ import annotations

from ..skills import Skill, load_library, mount, resolve


def skill_files(cfg: dict, role: str | None = None,
                library: dict[str, Skill] | None = None) -> dict:
    """The scratchpad files an agent must be invoked with for its skills to load.

    Covers the role AND every subagent it can spawn, because a subagent inherits
    the parent's state (minus its messages) — so a skill granted to `doc-analyst`
    has to be mounted by whoever spawns it. Each owner gets its own namespace, so
    inheriting the files does not mean inheriting the grant.
    """
    library = load_library() if library is None else library
    role = role or next(iter(cfg["agents"]))
    a = cfg["agents"][role]
    owned = {role: resolve(a.get("skills") or [], library)}
    for sub in a["subagents"]:
        owned[sub["name"]] = resolve(sub.get("skills") or [], library)
    return mount({o: s for o, s in owned.items() if s})


__all__ = ["skill_files"]
