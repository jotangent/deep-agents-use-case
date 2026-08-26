"""Building the deep agent and streaming a run: model, tracing, graph."""

from __future__ import annotations

import os

from .corpus import Corpus, make_doc_tools
from .renderer import Renderer
from .skills import Skill, load_library, mount, resolve, source_path


def make_model(cfg: dict):
    """Build a chat model for the configured provider.

    No temperature or max_tokens: both are left at the model's own defaults,
    because reasoning models reject an explicit temperature on both providers
    (Azure gpt-5/o-series accept only 1, Databricks-served Claude reasoning
    endpoints reject it outright) and an endpoint name does not reveal which
    you have. Add them back here if you need to pin them.

    Databricks has no native "databricks:" provider string in deepagents yet
    (langchain-ai/deepagents#2262), so both branches return an instance.
    create_deep_agent's `model` accepts `str | BaseChatModel | None`.
    """
    if cfg["provider"] == "databricks":
        from databricks_langchain import ChatDatabricks
        return ChatDatabricks(model=cfg["databricks"]["endpoint"])

    from langchain_openai import AzureChatOpenAI
    az = cfg["azure_openai"]
    return AzureChatOpenAI(
        azure_deployment=az["deployment"],
        api_version=az.get("api_version", "2024-10-21"),
        **_azure_model_name(az),
    )


# Model families with rules langchain only applies when `model` is known.
_REASONING = ("gpt-5", "o1", "o3", "o4")


def _azure_model_name(az: dict) -> dict:
    """`{"model": name}` for AzureChatOpenAI, or `{}` to leave it unset.

    Azure is given a *deployment* name, which is arbitrary, so nothing can infer
    the model from it. An explicit AZURE_OPENAI_MODEL wins; otherwise fall back
    to the deployment name, but only when it names a family we have a rule for —
    `model` is sent in the request body, so `prod-v2` must not leak into it.
    """
    explicit = az.get("model") or ""
    deployment = az.get("deployment") or ""
    name = explicit or (deployment if deployment.lower().startswith(_REASONING) else "")
    return {"model": name} if name else {}


def setup_langsmith(cfg: dict) -> str:
    """Enable tracing from env vars. LangChain auto-instruments from these, so
    turning tracing on is a config change, not a code change — nothing here
    imports langsmith.

    Note: trace payloads carry tool outputs, i.e. document text, to LangSmith's
    servers. Fine for public policy PDFs; check before using private documents.
    """
    if not cfg.get("enabled"):
        os.environ["LANGSMITH_TRACING"] = "false"
        return "off (disabled in config)"
    if not os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "false"
        return "off (LANGSMITH_API_KEY not set)"
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = cfg.get("project", "doc-comparer")
    return f"on -> project {cfg.get('project')}"


def skill_files(cfg: dict, role: str | None = None,
                library: dict[str, Skill] | None = None) -> dict:
    """The scratchpad files an agent must be invoked with for its skills to load.

    Covers the role AND every subagent it can spawn, because a subagent inherits
    the parent's state (minus its messages) — so a skill granted to `doc-analyst`
    has to be mounted by whoever spawns it. Each owner gets its own namespace, so
    inheriting the files does not mean inheriting the grant.
    """
    library = load_library() if library is None else library
    role = role or cfg["flow"][0]
    a = cfg["agents"][role]
    pool = {s["name"]: s for s in cfg.get("subagents") or []}
    owned = {role: resolve(a.get("skills") or [], library)}
    for name in a["subagents"]:
        owned[name] = resolve(pool[name].get("skills") or [], library)
    return mount({o: s for o, s in owned.items() if s})


def build_agent(cfg: dict, corpus: Corpus, model=None, role: str | None = None,
                library: dict[str, Skill] | None = None):
    """Assemble one deep agent by role. `model` is injectable so tests need no
    provider; `role` picks its prompt, its model override, its subagents and its
    skills out of the `agents:` map, and defaults to the first stage of the flow
    rather than to any name written down here.

    TodoListMiddleware supplies write_todos — it is OPT-IN in deepagents 0.7.x.
    A bare create_deep_agent() gives you the filesystem tools and `task` but NOT
    write_todos, and without it there is no plan to render. Each agent plans its
    own stage; the graph is the plan across stages.

    Subagents deliberately get no `tools` key: omitting it makes them inherit
    the parent's tools, including the scratchpad they need to write notes to.
    Their `skills:` list of names is swapped for the one source path that holds
    them — that is the shape deepagents' SubAgent spec expects.

    Skills only appear in the prompt if the matching files are in state, so an
    agent built here must be invoked with `skill_files(cfg, role)` merged into
    its `files`. The flow does that at the seam; `run()` does it for a bare agent.

    No checkpointer here — it belongs on the parent flow, which each agent
    inherits as a subgraph. Passing one to both opens two namespaces.
    """
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    role = role or cfg["flow"][0]
    a = cfg["agents"][role]
    pool = {s["name"]: s for s in cfg.get("subagents") or []}

    subagents = []
    for name in a["subagents"]:
        spec = dict(pool[name])
        if spec.pop("skills", None):
            spec["skills"] = [source_path(name)]
        subagents.append(spec)

    header = ("# This run\nCorpus:\n" +
              "\n".join(f"  - {n} ({len(p)} pages)" for n, p in corpus.docs.items()) + "\n\n")

    return create_deep_agent(
        model=model or make_model(a["model"]),
        tools=make_doc_tools(corpus),
        system_prompt=header + a["system_prompt"],
        subagents=subagents,
        skills=[source_path(role)] if a.get("skills") else None,
        middleware=[TodoListMiddleware()],
        name=role,
    )


def stream(graph, inputs, cfg: dict, renderer: Renderer) -> dict:
    """Stream any graph, rendering live, and return the final top-level state.

    `subgraphs=True` is what makes a staged agent's work visible: events from
    inside a node-invoked agent surface here with a namespace, which the
    renderer turns into a stage banner and an indent.
    """
    final = {}
    for event in graph.stream(
        inputs,
        config={"recursion_limit": cfg.get("recursion_limit", 200),
                "configurable": {"thread_id": cfg.get("thread_id", "compare")}},
        stream_mode=["updates", "values"],
        subgraphs=True,
    ):
        ns, mode, payload = event if len(event) == 3 else ((), "updates", event[-1])
        if mode == "updates":
            renderer.handle(ns, payload)
        elif mode == "values" and not ns and isinstance(payload, dict):
            final = payload
    return final


def run(agent, question: str, cfg: dict, renderer: Renderer,
        files: dict | None = None) -> dict:
    """Stream one bare deep agent, without the flow around it.

    `files` seeds the scratchpad — pass `skill_files(cfg, role)` here if the
    agent was built with skills, or they will not be in the prompt.
    """
    return stream(agent, {"messages": [{"role": "user", "content": question}],
                          "files": files or {}}, cfg, renderer)
