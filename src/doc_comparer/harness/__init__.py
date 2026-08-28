"""The reusable harness: what every agent needs and no agent knows about.

    model    build a chat model for the configured provider
    tracing  turn LangSmith on from env vars
    skills   the SKILL.md library, mounted per owner into a scratchpad
    stream   stream any graph through a Renderer

Nothing here names `comparer`, `writer` or `doc-analyst`. Lift this directory
into another project and only the agents/ tree has to change.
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
