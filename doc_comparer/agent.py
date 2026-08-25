"""Building the deep agent and streaming a run: model, tracing, graph."""

from __future__ import annotations

import os

from .corpus import Corpus, make_doc_tools
from .renderer import Renderer


def make_model(cfg: dict):
    """Build a chat model for the configured provider.

    Databricks has no native "databricks:" provider string in deepagents yet
    (langchain-ai/deepagents#2262), so both branches return an instance.
    create_deep_agent's `model` accepts `str | BaseChatModel | None`.
    """
    common = {"temperature": cfg.get("temperature", 0), "max_tokens": cfg.get("max_tokens", 8192)}

    if cfg["provider"] == "databricks":
        from databricks_langchain import ChatDatabricks
        return ChatDatabricks(model=cfg["databricks"]["endpoint"], **common)

    from langchain_openai import AzureChatOpenAI
    az = cfg["azure_openai"]
    named, common = _azure_rules(az, common)
    return AzureChatOpenAI(
        azure_deployment=az["deployment"],
        api_version=az.get("api_version", "2024-10-21"),
        **named,
        **common,
    )


# Families that reject temperature != 1. gpt-5-chat is the exception: it is in
# the gpt-5 family but still takes a temperature.
_REASONING = ("gpt-5", "o1", "o3", "o4")


def _azure_rules(az: dict, common: dict) -> tuple[dict, dict]:
    """Adapt the request to the model sitting behind the Azure deployment.

    Azure passes a *deployment* name, which is arbitrary, so neither we nor
    langchain can infer the model from it. An explicit AZURE_OPENAI_MODEL wins;
    otherwise fall back to the deployment name, but only when it names a family
    we have a rule for — `model` is sent in the request body, so `prod-v2` must
    not leak into it.

    We drop temperature ourselves rather than leaving it to langchain, which
    covers gpt-5 but not o3/o4.
    """
    explicit = az.get("model") or ""
    deployment = az.get("deployment") or ""
    name = explicit or (deployment if deployment.lower().startswith(_REASONING) else "")

    named = {"model": name} if name else {}
    lowered = name.lower()
    if lowered.startswith(_REASONING) and "chat" not in lowered:
        common = {k: v for k, v in common.items() if k != "temperature"}
    return named, common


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


def build_agent(cfg: dict, corpus: Corpus, model=None):
    """Assemble the deep agent. `model` is injectable so tests need no provider.

    TodoListMiddleware supplies write_todos — it is OPT-IN in deepagents 0.7.x.
    A bare create_deep_agent() gives you the filesystem tools and `task` but NOT
    write_todos, and without it there is no plan to render.

    Subagents deliberately get no `tools` key: omitting it makes them inherit
    the parent's tools, including the scratchpad they need to write notes to.
    """
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    header = ("# This run\nCorpus:\n" +
              "\n".join(f"  - {n} ({len(p)} pages)" for n, p in corpus.docs.items()) + "\n\n")

    return create_deep_agent(
        model=model or make_model(cfg["model"]),
        tools=make_doc_tools(corpus),
        system_prompt=header + cfg["system_prompt"],
        subagents=[dict(s) for s in (cfg.get("subagents") or [])],
        middleware=[TodoListMiddleware()],
        name="doc-comparer",
    )


def run(agent, question: str, cfg: dict, renderer: Renderer) -> dict:
    """Stream the agent, rendering live, and return the final state."""
    final = {}
    for event in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": cfg.get("recursion_limit", 200),
                "configurable": {"thread_id": "compare"}},
        stream_mode=["updates", "values"],
        subgraphs=True,
    ):
        ns, mode, payload = event if len(event) == 3 else ((), "updates", event[-1])
        if mode == "updates":
            renderer.handle(ns, payload)
        elif mode == "values" and not ns and isinstance(payload, dict):
            final = payload
    return final
