"""The chat model, per provider. No agent, no graph, no prompt.

Which provider, its credentials and its default model name are deployment
settings: they come from the environment, which .env fills in at load time.
"""

from __future__ import annotations

import os

_PROVIDERS = ("databricks", "azure_openai")

# The variable naming each provider's default model — what an agent gets when
# its own `model:` map does not name one. Kept as a map so config.py can say
# which variable is missing without hard-coding the pairing a second time.
_DEFAULT_ENV = {"databricks": "DATABRICKS_ENDPOINT",
                "azure_openai": "AZURE_OPENAI_DEPLOYMENT"}


def provider() -> str:
    """The active provider, from MODEL_PROVIDER. Defaults to databricks because
    .env is gitignored and a fresh clone has none."""
    p = os.environ.get("MODEL_PROVIDER", "databricks").strip().lower()
    if p not in _PROVIDERS:
        raise ValueError(f"MODEL_PROVIDER must be one of {_PROVIDERS}, got {p!r}")
    return p


def default_model(active: str | None = None) -> str:
    """The active provider's default model name, from the environment — "" when
    it is unset. Only agents that do not name their own ever need it."""
    return os.environ.get(_DEFAULT_ENV[active or provider()], "").strip()


def make_model(overrides: dict | None = None):
    """Build the chat model for the active provider.

    `overrides` is one agent's `model:` map, provider name -> model name. A
    missing entry falls back to DATABRICKS_ENDPOINT / AZURE_OPENAI_DEPLOYMENT.

    No temperature or max_tokens: reasoning models reject an explicit
    temperature on both providers and an endpoint name does not reveal which you
    have, so both stay at the model's defaults. Pin them here if you need to.

    Databricks has no native "databricks:" provider string in deepagents yet
    (langchain-ai/deepagents#2262), so both branches return an instance.
    """
    active = provider()
    name = (overrides or {}).get(active) or default_model(active)

    if active == "databricks":
        from databricks_langchain import ChatDatabricks
        return ChatDatabricks(model=name)

    from langchain_openai import AzureChatOpenAI
    return AzureChatOpenAI(
        azure_deployment=name,
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        **_azure_model_name(name),
    )


# Model families with rules langchain only applies when `model` is known.
_REASONING = ("gpt-5", "o1", "o3", "o4")


def _azure_model_name(deployment: str) -> dict:
    """`{"model": name}` for AzureChatOpenAI, or `{}` to leave it unset.

    A deployment name is arbitrary, so nothing can infer the model from it. An
    optional AZURE_OPENAI_MODEL wins — read from the environment here, the one
    place it is used, and needed only for a deployment named something opaque
    like `prod-v2`; a self-describing name needs nothing. Otherwise the
    deployment name, but only when it names a family we have a rule for:
    `model` goes in the request body, so `prod-v2` must not.
    """
    name = os.environ.get("AZURE_OPENAI_MODEL") or ""
    deployment = deployment or ""
    name = name or (deployment if deployment.lower().startswith(_REASONING) else "")
    return {"model": name} if name else {}
