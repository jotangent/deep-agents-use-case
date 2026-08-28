"""Paths, the merged configuration, and tracing.

config.yaml plus one directory per agent go in; one dict comes out, and callers
see only that shape:

    cfg["docs"] ["run"] ["review"] ["question"]
    cfg["agents"][role]["system_prompt"] ["task_prompt"] ["reads"] ["writes"]
                       ["skills"] ["model"] ["subagents"] ["subagent_dirs"] ["report"]

`cfg["agents"][role]["model"]` is a provider name -> model name map, possibly
empty. Which provider is active, and the model name to use when that map does
not name one, are deployment settings read from the environment by model.py —
they are not in the YAML at all.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from .model import _DEFAULT_ENV, _PROVIDERS, default_model, provider

# ── where things are on disk ───────────────────────────────────────────────
# Resolved from this file's own location. These are the constants that break
# silently: a wrong parent count does not raise at import time, it resolves to a
# directory that is not there, and the failure surfaces as a missing config or a
# report written into the wrong folder.

PACKAGE_DIR = Path(__file__).resolve().parent          # src/doc_comparer
REPO_ROOT = PACKAGE_DIR.parent.parent                  # repo/
# config.yaml ships INSIDE the package — it says what the app is, so an
# installed copy has to carry it. The .env belongs to the deployment, not the
# package, and stays at the repo root, as does the report the run writes there.
CONFIG_PATH = PACKAGE_DIR / "config.yaml"
ENV_PATH = REPO_ROOT / ".env"
AGENTS_DIR = PACKAGE_DIR / "agents"

# Used only when `review:` names no revision_prompt of its own. The shipped
# config.yaml has a fuller one; this is the floor, so a stage asked to revise is
# never handed the comments with no instruction attached.
DEFAULT_REVISION_PROMPT = """## Revision requested
A human reviewed your previous output and asked for changes. Your previous files
are in the scratchpad — read them, then revise them in place.

Feedback:
{comments}
"""


def _read(path: Path) -> str:
    """A prompt file's text, or "" if absent — so a half-written agent directory
    fails in `_normalize` with the agent and the missing key named."""
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _load_agent(folder: Path) -> dict:
    """One agent directory as the dict the merged config carries for it.

    agent.yaml holds the contract; prompt.md holds the system prompt, because it
    is long prose and a block scalar is a bad place to edit prose.
    """
    a = yaml.safe_load(_read(folder / "agent.yaml")) or {}
    a["system_prompt"] = _read(folder / "prompt.md")
    a["task_prompt"] = a.pop("task", "")
    # `subagents:` names directories; the specs themselves are read from them,
    # so a subagent cannot be declared in one place and defined in another.
    dirs = list(a.get("subagents") or [])
    a["subagents"] = [_load_subagent(folder / "subagents" / d) for d in dirs]
    # A subagent's spec name and its directory name need not match — the
    # directory has to be importable, the name is what the model calls — and
    # the skills loader needs the mapping. It goes on the AGENT: anything left
    # on a subagent spec is passed straight through to the agent builder, which
    # would reject an unknown key.
    a["subagent_dirs"] = {s["name"]: d for s, d in zip(a["subagents"], dirs)}
    return a


def _load_subagent(folder: Path) -> dict:
    """One subagents/<dir>/ as a deepagents SubAgent spec.

    `name` comes from subagent.yaml, not the directory: a directory name has to
    be importable, while the name is free text the model delegates by.
    """
    spec = yaml.safe_load(_read(folder / "subagent.yaml")) or {}
    spec["system_prompt"] = _read(folder / "prompt.md")
    return spec


def _normalize(cfg: dict, agents_dir: str | Path = AGENTS_DIR) -> dict:
    """Fill in defaults and validate the cross-references.

    Checked here rather than at run time, because a typo would otherwise surface
    minutes into a paid run. The stages themselves are NOT declared here —
    graph.py wires them by hand; this map only says what each stage is.
    """
    from .skills import read_skills, skills_dir

    for role, a in cfg["agents"].items():
        missing = [k for k in ("system_prompt", "task_prompt") if not a.get(k)]
        if missing:
            raise ValueError(f"agents.{role} missing: {', '.join(missing)}")
        a.setdefault("reads", [])
        a.setdefault("writes", ["/*"])
        a.setdefault("subagents", [])
        a.setdefault("skills", [])
        dirs = a.setdefault("subagent_dirs", {})
        # An optional model name PER PROVIDER, because flipping MODEL_PROVIDER
        # alone has to keep the app running and a name for one provider means
        # nothing to the other. Whatever it does not name falls back to the
        # environment's default. A typo in a provider key would otherwise be a
        # silent fallback, so it is rejected here, naming the agent.
        a.setdefault("model", {})
        unknown = [k for k in a["model"] if k not in _PROVIDERS]
        if unknown:
            raise ValueError(f"agents.{role}.model names unknown providers: "
                             f"{', '.join(sorted(unknown))} — expected "
                             f"{', '.join(_PROVIDERS)}")
        # Subagents belong to the agent that spawns them — no shared pool.
        for i, sub in enumerate(a["subagents"]):
            missing = [k for k in ("name", "description", "system_prompt")
                       if not sub.get(k)]
            if missing:
                raise ValueError(f"agents.{role}.subagents[{i}] missing: "
                                 f"{', '.join(missing)}")
            sub.setdefault("skills", [])
            name = sub["name"]
            try:
                read_skills(skills_dir(role, agents_dir, dirs.get(name, name)),
                            sub["skills"])
            except ValueError as e:
                raise ValueError(f"agents.{role}.subagents.{name}: {e}") from e
        try:
            read_skills(skills_dir(role, agents_dir), a["skills"])
        except ValueError as e:
            raise ValueError(f"agents.{role}: {e}") from e

    return cfg


def load_config(path: str | Path = CONFIG_PATH, *,
                agents_dir: str | Path = AGENTS_DIR) -> dict:
    """Load config.yaml and every agent directory into one merged dict.

    Values are literal — no variable substitution. Nothing about the deployment
    appears in the YAML: which provider, its credentials and its default model
    name are read from the environment by model.py and the LangChain SDKs, and
    .env is loaded here so they are there when they do. `agents_dir` is
    injectable, and since skills resolve inside it, that relocates the whole lot.
    """
    load_dotenv(ENV_PATH, override=False)
    # Once, here: a bad MODEL_PROVIDER must fail before anything is built, not
    # at the first model call minutes into a run.
    active = provider()

    cfg: dict = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    # Sorted so the map's order is the directory listing's, not the filesystem's.
    root = Path(agents_dir)
    cfg["agents"] = {d.name: _load_agent(d)
                     for d in sorted(root.iterdir() if root.is_dir() else [])
                     if (d / "agent.yaml").is_file()}

    # The one key with nothing sensible to default to: a run needs an ask.
    if not cfg.get("question"):
        raise ValueError("config.yaml is missing required key: question")
    if not cfg["agents"]:
        raise ValueError(f"no agents found in {root} — each needs an agent.yaml")
    # Absent means off, so a config written before the gates existed still loads
    # and still runs straight through.
    rv = cfg.setdefault("review", {})
    rv["enabled"] = str(rv.get("enabled", False)).lower() in ("1", "true", "yes", "on")
    rv.setdefault("revision_prompt", DEFAULT_REVISION_PROMPT)
    _normalize(cfg, agents_dir)

    # An agent that names no model of its own for the active provider falls back
    # to the environment's default, so that default has to be there. Checked
    # here, with the agents known, because only they say whether it is needed:
    # a tree where every agent names its own does not need it at all. Left to
    # the first call it would surface as an empty model name deep inside a
    # provider SDK, with the earlier stages already run and paid for.
    if not default_model(active):
        bare = sorted(r for r, a in cfg["agents"].items() if not a["model"].get(active))
        if bare:
            raise ValueError(
                f"{_DEFAULT_ENV[active]} is not set in .env, and these agents "
                f"name no {active} model of their own: {', '.join(bare)}. Set it, "
                f"or give each a `model:` block naming one.")
    return cfg


# ── tracing ────────────────────────────────────────────────────────────────

def setup_langsmith() -> str:
    """Enable tracing from env vars — LANGSMITH_ENABLED, LANGSMITH_API_KEY and
    LANGSMITH_PROJECT, all set in .env. LangChain auto-instruments from these,
    so this is a deployment change, not a code change — nothing here imports
    langsmith.

    Trace payloads carry TOOL OUTPUTS — whatever your resource hands back — to
    LangSmith's servers. Fine for public material; check before private data.
    """
    enabled = os.environ.get("LANGSMITH_ENABLED", "").strip().lower()
    if enabled not in ("1", "true", "yes", "on"):
        os.environ["LANGSMITH_TRACING"] = "false"
        return "off (LANGSMITH_ENABLED not set)"
    if not os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "false"
        return "off (LANGSMITH_API_KEY not set)"
    project = os.environ.get("LANGSMITH_PROJECT") or "agents"
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = project
    return f"on -> project {project}"
