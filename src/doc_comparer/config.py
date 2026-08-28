"""Loading and validating the configuration.

It arrives in pieces — config.yaml for everything that is not an agent, and one
directory per agent holding its own agent.yaml, prompt.md and task.md — and
leaves as one merged dict. Callers see the merged shape and nothing else:

    cfg["model"] / ["docs"] / ["run"] / ["review"] / ["langsmith"] / ["question"]
    cfg["agents"][role]["system_prompt"]   <- that agent's prompt.md
    cfg["agents"][role]["task_prompt"]     <- its task.md
    cfg["agents"][role]["reads"] / ["writes"] / ["skills"] / ["model"]
    cfg["agents"][role]["subagents"]       <- one dict per subagents/<dir>/

Keeping that shape is what lets graph.py, the diagram and both front ends stay
indifferent to how many files it took to build.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from dotenv import load_dotenv

if TYPE_CHECKING:
    from .skills import Skill

# ── where things are on disk ───────────────────────────────────────────────
# Resolved from this file's own location. These are the constants that break
# silently: a wrong parent count does not raise at import time, it resolves to a
# directory that is not there, and the failure surfaces as a missing config or a
# report written into the wrong folder.

PACKAGE_DIR = Path(__file__).resolve().parent          # src/doc_comparer
REPO_ROOT = PACKAGE_DIR.parent.parent                  # repo/
CONFIG_PATH = REPO_ROOT / "config.yaml"
ENV_PATH = REPO_ROOT / ".env"
AGENTS_DIR = PACKAGE_DIR / "agents"
SHARED_SKILLS_DIR = PACKAGE_DIR / "shared" / "skills"

_ENV = re.compile(r"\$\{([A-Za-z_]\w*)(?::-([^}]*))?\}")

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
    """A prompt file's text, or "" if it is not there.

    Absent rather than raising, so a half-written agent directory fails in
    `_normalize` with the agent and the missing key named, the same way a config
    with an empty prompt always has.
    """
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _load_agent(folder: Path, sub) -> dict:
    """One agent directory as the dict the merged config carries for it.

    The YAML holds the contract — globs, skills, subagent directories, an
    optional model override. The prompts are files beside it, because a prompt
    is prose and a block scalar is a bad place to edit prose.
    """
    a = sub(yaml.safe_load(_read(folder / "agent.yaml")) or {})
    a["system_prompt"] = _read(folder / "prompt.md")
    a["task_prompt"] = _read(folder / "task.md")
    # `subagents:` names directories; the specs themselves are read from them,
    # so a subagent cannot be declared in one place and defined in another.
    a["subagents"] = [_load_subagent(folder / "subagents" / name, sub)
                      for name in (a.get("subagents") or [])]
    return a


def _load_subagent(folder: Path, sub) -> dict:
    """One subagents/<dir>/ as a deepagents SubAgent spec.

    `name` comes from subagent.yaml, not from the directory: the directory has
    to be importable (`doc_analyst`) and the name is what the model calls
    (`doc-analyst`).
    """
    spec = sub(yaml.safe_load(_read(folder / "subagent.yaml")) or {})
    spec["system_prompt"] = _read(folder / "prompt.md")
    return spec


def _normalize(cfg: dict, library: dict[str, Skill] | None = None) -> dict:
    """Fill in defaults and validate the cross-references.

    Names are checked here rather than at run time, because a typo would
    otherwise surface minutes into a paid run: a subagent missing a required
    key, or anyone naming a skill that is not in the library.

    The stages themselves are NOT declared here — `doc_comparer/graph.py` wires
    the graph by hand. This map only says what each stage is.
    """
    from .skills import load_library, resolve

    library = load_library() if library is None else library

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


def load_config(path: str | Path = CONFIG_PATH, skills_roots=None, *,
                agents_dir: str | Path = AGENTS_DIR) -> dict:
    """Load config.yaml and every agent directory, substituting ${VAR}.

    ${VAR} and ${VAR:-default} are substituted in every YAML file — the global
    one and each agent's — but not in the prompts, which are prose and go in
    verbatim.

    Reads .env first so credentials land in os.environ before substitution.
    override=False means anything already exported in the shell wins over .env.

    `agents_dir` is injectable for the same reason `skills_roots` is: a test can
    point the loader at a throwaway tree.
    """
    from .skills import load_library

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

    # Sorted so the map's order is the directory listing's, not the filesystem's.
    root = Path(agents_dir)
    cfg["agents"] = {d.name: _load_agent(d, sub)
                     for d in sorted(root.iterdir() if root.is_dir() else [])
                     if (d / "agent.yaml").is_file()}

    for key in ("model", "question"):
        if not cfg.get(key):
            raise ValueError(f"config.yaml is missing required key: {key}")
    if not cfg["agents"]:
        raise ValueError(f"no agents found in {root} — each needs an agent.yaml")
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
    return _normalize(cfg, load_library(skills_roots))


# ── tracing ────────────────────────────────────────────────────────────────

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
