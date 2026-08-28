"""Assembling a deep agent from its directory — the one create_deep_agent call.

Everything that differs between agents arrives as data: prompts, globs, skills
and the model override from the merged config; tools from the table below.
"""

from __future__ import annotations

from .agents.comparer import tools as comparer_tools
from .agents.comparer.subagents.doc_analyst import tools as doc_analyst_tools
from .agents.writer import tools as writer_tools
from .corpus import make_doc_tools
from .model import make_model
from .skills import source_path

# What each agent is made of, in Python. Everything else about an agent lives in
# its own directory. Adding an agent: a directory under agents/, an entry here,
# and a node and an edge in graph.py.
AGENTS = {
    "comparer": {
        "tools": comparer_tools.make_tools,
        # Keyed by the name deepagents delegates to, not the directory name.
        "subagent_tools": {"doc-analyst": doc_analyst_tools.make_tools},
    },
    "writer": {
        "tools": writer_tools.make_tools,
        "subagent_tools": {},
    },
}


def build_agent(role, cfg, corpus, *, model=None):
    """Assemble one deep agent by role. Returns a compiled graph.

    `model` is injectable so tests need no provider. Skills only appear in the
    prompt if the matching files are in state, so an agent built here must be
    invoked with `skill_files(cfg, role)` merged into its `files` — the flow
    does that at the seam, and `run()` does it for a bare agent.
    """
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    a, spec = cfg["agents"][role], AGENTS[role]

    subagents = []
    for sub in a["subagents"]:
        s = dict(sub)
        if s.pop("skills", None):
            s["skills"] = [source_path(s["name"])]
        # Only when non-empty. `tools: []` would strip the inherited scratchpad
        # tools rather than add nothing.
        make = spec["subagent_tools"].get(s["name"])
        if make and (tools := make(corpus)):
            s["tools"] = tools
        subagents.append(s)

    header = ("# This run\nCorpus:\n" +
              "\n".join(f"  - {n} ({len(p)} pages)"
                        for n, p in corpus.docs.items()) + "\n\n")

    # TodoListMiddleware supplies write_todos — it is OPT-IN in deepagents 0.7.x.
    # No checkpointer here: the parent flow owns it and each agent inherits it as
    # a subgraph.
    return create_deep_agent(
        model=model or make_model(a["model"]),
        tools=[*make_doc_tools(corpus), *spec["tools"](corpus)],
        system_prompt=header + a["system_prompt"],
        subagents=subagents,
        skills=[source_path(role)] if a.get("skills") else None,
        middleware=[TodoListMiddleware()],
        name=role,
    )
