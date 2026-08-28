"""Assembling a deep agent from its directory — the one create_deep_agent call.

Everything that differs between agents arrives as data: prompts, globs, skills
and the model override from the merged config; tools from the caller.
"""

from __future__ import annotations

from .model import make_model
from .skills import source_path


def build_agent(role, cfg, *, tools=(), subagent_tools=None, model=None, header=""):
    """Assemble one deep agent by role. Returns a compiled graph.

    `tools` are already built — the caller owns whatever they close over.
    `subagent_tools` maps a subagent's delegation name to its own tool list.
    `header` is prepended to the system prompt: run-specific context the caller
    computes and this function does not interpret.

    Skills reach the prompt only if their files are in state, so whatever
    invokes this must merge `skill_files(cfg, role)` into `files`.
    """
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    a = cfg["agents"][role]
    subagent_tools = subagent_tools or {}

    subagents = []
    for sub in a["subagents"]:
        s = dict(sub)
        if s.pop("skills", None):
            s["skills"] = [source_path(s["name"])]
        # Only when non-empty. `tools: []` would strip the subagent's INHERITED
        # scratchpad tools rather than add nothing.
        if t := subagent_tools.get(s["name"]):
            s["tools"] = t
        subagents.append(s)

    # TodoListMiddleware supplies write_todos — it is OPT-IN in deepagents 0.7.x.
    # No checkpointer here: the parent flow owns it and each agent inherits it as
    # a subgraph.
    return create_deep_agent(
        model=model or make_model(a["model"]),
        tools=list(tools),
        system_prompt=header + a["system_prompt"],
        subagents=subagents,
        skills=[source_path(role)] if a.get("skills") else None,
        middleware=[TodoListMiddleware()],
        name=role,
    )
