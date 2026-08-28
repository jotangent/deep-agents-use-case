"""Shared modules every other part of the project imports.

    model    build a chat model for the configured provider
    tracing  turn LangSmith on from env vars
    skills   the SKILL.md library, mounted per owner into a scratchpad
    stream   stream any graph through a Renderer

None of it is the agent harness — that is deepagents, and it is in the
lockfile. This is the plumbing around a run: what sets one up and what watches
it. Nothing here names `comparer`, `writer` or `doc-analyst`, so this directory
lifts into another project unchanged and only agents/ has to be rewritten.
"""

from __future__ import annotations

from .model import make_model
from .skills import Skill, is_mounted, load_library, mount, resolve, source_path
from .stream import run, stream
from .tracing import setup_langsmith

__all__ = [
    "make_model", "setup_langsmith", "run", "stream",
    "Skill", "load_library", "mount", "resolve", "source_path", "is_mounted",
]
