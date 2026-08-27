"""Loading and validating agent_config.yaml."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .skills import SKILLS_DIR, Skill, load_library, resolve

CONFIG_PATH = Path(__file__).resolve().parent.parent / "agent_config.yaml"
ENV_PATH = CONFIG_PATH.parent / ".env"

_ENV = re.compile(r"\$\{([A-Za-z_]\w*)(?::-([^}]*))?\}")

# Used only when `review:` names no revision_prompt of its own. The shipped
# agent_config.yaml has a fuller one; this is the floor, so a stage asked to
# revise is never handed the comments with no instruction attached.
DEFAULT_REVISION_PROMPT = """## Revision requested
A human reviewed your previous output and asked for changes. Your previous files
are in the scratchpad — read them, then revise them in place.

Feedback:
{comments}
"""


def _normalize(cfg: dict, library: dict[str, Skill] | None = None) -> dict:
    """Fill in defaults, validate the cross-references, and lift old configs.

    Names are checked here rather than at run time, because a typo would
    otherwise surface minutes into a paid run: a subagent missing a required
    key, or anyone naming a skill that is not in the library.

    The lift: a config from before the graph had one top-level `system_prompt`
    and a flat `subagents:` list. That is one agent doing every phase, so it
    becomes a single `comparer` that starts with an empty scratchpad, may write
    anything, and owns those subagents. Configs that already have an `agents:`
    map are left alone.

    The stages themselves are NOT declared here — `doc_comparer/flow.py` wires
    the graph by hand. This map only says what each stage is.
    """
    library = load_library() if library is None else library

    if not cfg.get("agents"):
        cfg["agents"] = {"comparer": {
            "system_prompt": cfg["system_prompt"],
            "task_prompt": cfg.get("question", ""),
            "reads": [],
            "writes": ["/*"],
            "subagents": cfg.get("subagents") or [],
        }}

    for role, a in cfg["agents"].items():
        missing = [k for k in ("system_prompt", "task_prompt") if not a.get(k)]
        if missing:
            raise ValueError(f"agents.{role} missing: {', '.join(missing)}")
        a.setdefault("reads", [])
        a.setdefault("writes", ["/*"])
        a.setdefault("subagents", [])
        a.setdefault("skills", [])
        # Per-agent model overrides fall back to the top-level model block, so
        # an agent only names the keys it wants to change.
        a["model"] = {**cfg["model"], **(a.get("model") or {})}
        # Subagents belong to the agent that spawns them — no shared pool.
        for i, sub in enumerate(a["subagents"]):
            missing = [k for k in ("name", "description", "system_prompt")
                       if not sub.get(k)]
            if missing:
                raise ValueError(f"agents.{role}.subagents[{i}] missing: "
                                 f"{', '.join(missing)}")
            sub.setdefault("skills", [])
            try:
                resolve(sub["skills"], library)
            except ValueError as e:
                raise ValueError(f"agents.{role}.subagents.{sub['name']}: {e}") from e
        try:
            resolve(a["skills"], library)
        except ValueError as e:
            raise ValueError(f"agents.{role}: {e}") from e

    return cfg


def load_config(path: str | Path = CONFIG_PATH,
                skills_dir: str | Path = SKILLS_DIR) -> dict:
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

    for key in ("model", "question"):
        if not cfg.get(key):
            raise ValueError(f"agent_config.yaml is missing required key: {key}")
    if not cfg.get("agents") and not cfg.get("system_prompt"):
        raise ValueError("agent_config.yaml needs an `agents:` map "
                         "(or a top-level system_prompt in the old shape)")
    provider = cfg["model"].get("provider")
    if provider not in ("databricks", "azure_openai"):
        raise ValueError(f"model.provider must be 'databricks' or 'azure_openai', got {provider!r}")
    ls = cfg.setdefault("langsmith", {})
    ls["enabled"] = str(ls.get("enabled", False)).lower() in ("1", "true", "yes", "on")
    # Absent means off, so a config written before the gates existed still loads
    # and still runs straight through.
    rv = cfg.setdefault("review", {})
    rv["enabled"] = str(rv.get("enabled", False)).lower() in ("1", "true", "yes", "on")
    rv.setdefault("revision_prompt", DEFAULT_REVISION_PROMPT)
    return _normalize(cfg, load_library(skills_dir))
