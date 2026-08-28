"""The `comparer` stage: survey the corpus, frame the questions, delegate.

Everything this agent is lives in this directory — its prompts, its globs, its
skills, its subagent. `build()` is the only thing it exposes, and every agent
exposes exactly that, with the same signature, so the graph can treat them
alike.
"""

from __future__ import annotations

from ...harness.model import make_model
from ...harness.skills import Skill, source_path
from ...shared.tools.corpus import Corpus, make_doc_tools
from .middleware import MIDDLEWARE
from .subagents.doc_analyst.tools import TOOLS as DOC_ANALYST_TOOLS
from .tools import TOOLS

ROLE = "comparer"

# A subagent's private tools, by the name deepagents delegates to. Empty lists
# stay out of the spec entirely — see the loop in build().
SUBAGENT_TOOLS = {"doc-analyst": DOC_ANALYST_TOOLS}


def build(cfg: dict, corpus: Corpus, *, model=None,
          library: dict[str, Skill] | None = None):
    """Assemble this agent. Returns a compiled deep agent graph.

    `model` is injectable so tests need no provider. The prompt, the model
    override, the subagents and the skills all come out of this directory's own
    `agent.yaml` / `prompt.md` / `task.md`, via the merged config.

    TodoListMiddleware supplies write_todos — it is OPT-IN in deepagents 0.7.x.
    A bare create_deep_agent() gives you the filesystem tools and `task` but NOT
    write_todos, and without it there is no plan to render. Each agent plans its
    own stage; the graph is the plan across stages.

    Subagents are declared in this directory, under subagents/, and belong to
    this agent alone. They deliberately get no `tools` key unless they have
    private tools of their own: omitting it makes them inherit the parent's
    tools, including the scratchpad they need to write notes to. Their `skills:`
    list of names is swapped for the one source path that holds them — that is
    the shape deepagents' SubAgent spec expects.

    Skills only appear in the prompt if the matching files are in state, so an
    agent built here must be invoked with `skill_files(cfg, role)` merged into
    its `files`. The flow does that at the seam; `run()` does it for a bare agent.

    No checkpointer here — it belongs on the parent flow, which each agent
    inherits as a subgraph. Passing one to both opens two namespaces.
    """
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    a = cfg["agents"][ROLE]

    subagents = []
    for sub in a["subagents"]:
        spec = dict(sub)
        if spec.pop("skills", None):
            spec["skills"] = [source_path(spec["name"])]
        # Only when non-empty. `tools: []` would strip the inherited scratchpad
        # tools rather than add nothing.
        if tools := SUBAGENT_TOOLS.get(spec["name"]):
            spec["tools"] = tools
        subagents.append(spec)

    header = ("# This run\nCorpus:\n" +
              "\n".join(f"  - {n} ({len(p)} pages)" for n, p in corpus.docs.items()) + "\n\n")

    return create_deep_agent(
        model=model or make_model(a["model"]),
        tools=[*make_doc_tools(corpus), *TOOLS],
        system_prompt=header + a["system_prompt"],
        subagents=subagents,
        skills=[source_path(ROLE)] if a.get("skills") else None,
        middleware=[TodoListMiddleware(), *MIDDLEWARE],
        name=ROLE,
    )


def studio_build():
    """Zero-argument factory for LangGraph Studio — see agents/studio_inputs."""
    from .. import studio_inputs

    return build(*studio_inputs())


__all__ = ["build", "studio_build", "ROLE"]
