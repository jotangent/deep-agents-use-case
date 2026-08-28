"""The chat model, per provider. No agent, no graph, no prompt."""

from __future__ import annotations

import os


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

    The env var is read here rather than substituted into config.yaml: this is
    the only place it is used, and it is the only config value that has to come
    from the environment.
    """
    explicit = az.get("model") or os.environ.get("AZURE_OPENAI_MODEL") or ""
    deployment = az.get("deployment") or ""
    name = explicit or (deployment if deployment.lower().startswith(_REASONING) else "")
    return {"model": name} if name else {}
