"""Loading and validating the configuration.

It arrives in pieces — config.yaml for everything that is not an agent, and one
directory per agent holding its own agent.yaml and prompt.md — and
leaves as one merged dict. Callers see the merged shape and nothing else:

    cfg["model"] / ["docs"] / ["run"] / ["review"] / ["langsmith"] / ["question"]
    cfg["agents"][role]["system_prompt"]   <- that agent's prompt.md
    cfg["agents"][role]["task_prompt"]     <- its agent.yaml `task:`
    cfg["agents"][role]["reads"] / ["writes"] / ["skills"] / ["model"]
    cfg["agents"][role]["subagent_dirs"]   <- spec name -> its directory
    cfg["agents"][role]["subagents"]       <- one dict per subagents/<dir>/

Keeping that shape is what lets graph.py, the diagram and both front ends stay
indifferent to how many files it took to build.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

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


def _load_agent(folder: Path) -> dict:
    """One agent directory as the dict the merged config carries for it.

    The YAML holds the contract — globs, skills, subagent directories, the task
    prompt, an optional model override. The system prompt is a file beside it,
    because it is long prose and a block scalar is a bad place to edit prose.
    """
    a = yaml.safe_load(_read(folder / "agent.yaml")) or {}
    a["system_prompt"] = _read(folder / "prompt.md")
    a["task_prompt"] = a.pop("task", "")
    # `subagents:` names directories; the specs themselves are read from them,
    # so a subagent cannot be declared in one place and defined in another.
    dirs = list(a.get("subagents") or [])
    a["subagents"] = [_load_subagent(folder / "subagents" / d) for d in dirs]
    # The spec name is hyphenated (`doc-analyst`), its directory is not
    # (`doc_analyst`), and the skills loader needs the mapping. It goes on the
    # AGENT: anything left on a subagent spec is passed straight through to
    # create_deep_agent, which would reject an unknown key.
    a["subagent_dirs"] = {s["name"]: d for s, d in zip(a["subagents"], dirs)}
    return a


def _load_subagent(folder: Path) -> dict:
    """One subagents/<dir>/ as a deepagents SubAgent spec.

    `name` comes from subagent.yaml, not from the directory: the directory has
    to be importable (`doc_analyst`) and the name is what the model calls
    (`doc-analyst`).
    """
    spec = yaml.safe_load(_read(folder / "subagent.yaml")) or {}
    spec["system_prompt"] = _read(folder / "prompt.md")
    return spec


def _normalize(cfg: dict, agents_dir: str | Path = AGENTS_DIR) -> dict:
    """Fill in defaults and validate the cross-references.

    Names are checked here rather than at run time, because a typo would
    otherwise surface minutes into a paid run: a subagent missing a required
    key, or anyone naming a skill with no folder behind it.

    The stages themselves are NOT declared here — `doc_comparer/graph.py` wires
    the graph by hand. This map only says what each stage is.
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

    Values are literal — there is no ${VAR} substitution. Credentials never
    appear in the YAML anyway: model.py and the LangChain SDKs read
    DATABRICKS_TOKEN, AZURE_OPENAI_API_KEY and LANGSMITH_API_KEY straight from
    the environment. .env is loaded here so they are there when they do;
    override=False means anything already exported in the shell wins.

    `agents_dir` is injectable so a test can point the loader at a throwaway
    tree — skills are resolved inside it too, so that relocates the whole lot.
    """
    load_dotenv(ENV_PATH, override=False)

    cfg: dict = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    # Sorted so the map's order is the directory listing's, not the filesystem's.
    root = Path(agents_dir)
    cfg["agents"] = {d.name: _load_agent(d)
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
    return _normalize(cfg, agents_dir)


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
