"""Loading and validating agent_config.yaml."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

CONFIG_PATH = Path(__file__).resolve().parent.parent / "agent_config.yaml"
ENV_PATH = CONFIG_PATH.parent / ".env"

_ENV = re.compile(r"\$\{([A-Za-z_]\w*)(?::-([^}]*))?\}")


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    """Load agent_config.yaml, substituting ${VAR} and ${VAR:-default}.

    Reads .env first so credentials land in os.environ before substitution.
    override=False means anything already exported in the shell wins over .env.
    """
    load_dotenv(ENV_PATH, override=False)

    def sub(v: Any) -> Any:
        if isinstance(v, str):
            return _ENV.sub(lambda m: os.environ.get(m.group(1)) or m.group(2) or "", v)
        if isinstance(v, dict):
            return {k: sub(x) for k, x in v.items()}
        if isinstance(v, list):
            return [sub(x) for x in v]
        return v

    cfg: dict = sub(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    for key in ("model", "system_prompt", "question"):
        if not cfg.get(key):
            raise ValueError(f"agent_config.yaml is missing required key: {key}")
    provider = cfg["model"].get("provider")
    if provider not in ("databricks", "azure_openai"):
        raise ValueError(f"model.provider must be 'databricks' or 'azure_openai', got {provider!r}")
    for i, sa in enumerate(cfg.get("subagents") or []):
        missing = [k for k in ("name", "description", "system_prompt") if not sa.get(k)]
        if missing:
            raise ValueError(f"subagents[{i}] missing: {', '.join(missing)}")
    ls = cfg.setdefault("langsmith", {})
    ls["enabled"] = str(ls.get("enabled", False)).lower() in ("1", "true", "yes", "on")
    return cfg
