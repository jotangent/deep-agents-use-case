"""Name -> the callable that builds that agent.

An explicit dict, not a directory scan: the set of agents the graph can wire is
worth being able to read in one line, and an agent directory that is half
written should not become a runnable stage by existing.
"""

from __future__ import annotations

from .comparer import build as build_comparer
from .writer import build as build_writer

AGENTS = {"comparer": build_comparer, "writer": build_writer}

__all__ = ["AGENTS"]
