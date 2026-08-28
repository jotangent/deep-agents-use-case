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

from ..harness.skills import Skill, load_library, mount, resolve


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


def studio_inputs():
    """(cfg, corpus) for the zero-argument LangGraph Studio factories.

    Studio loads a graph by calling a factory with no arguments, so `build()`
    and `build_flow()` — which both need a loaded config and a built Corpus —
    cannot be pointed at directly. The folder comes from DOC_FOLDER because
    Studio has nobody to ask. Nothing in a real run goes through here.
    """
    import os

    from ..config import load_config
    from ..shared.tools.corpus import Corpus

    cfg = load_config()
    folder = os.environ.get("DOC_FOLDER")
    if not folder:
        raise ValueError("set DOC_FOLDER to the folder of PDFs to open in Studio")
    return cfg, Corpus(folder, cfg.get("docs") or {})


__all__ = ["skill_files", "studio_inputs"]
