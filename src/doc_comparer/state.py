"""What crosses a stage boundary, and the two functions that decide it.

`FlowState` is the parent graph's channel set; `file_merge` is its scratchpad
reducer; `select` is the reads/writes contract applied to a scratchpad. They sit
apart from graph.py because they are the shape of the data, not the wiring — a
front end can reason about a checkpoint without importing the graph.
"""

from __future__ import annotations

import operator
from fnmatch import fnmatch
from typing import Annotated, TypedDict


def file_merge(left: dict | None, right: dict | None) -> dict:
    """Merge one stage's file writes into the scratchpad.

    Matches deepagents' delta semantics, including a None value DELETING the
    key. A plain dict channel would let each stage clobber the last one's work.
    """
    merged = dict(left or {})
    for path, data in (right or {}).items():
        if data is None:
            merged.pop(path, None)
        else:
            merged[path] = data
    return merged


class FlowState(TypedDict):
    """What crosses a stage boundary — and nothing more.

    The Corpus is deliberately absent: it is megabytes of extracted PDF text
    and would land in every checkpoint. Only `folder` is kept, which is enough
    to rebuild it deterministically with no model and no network.
    """

    question: str
    folder: str
    files: Annotated[dict, file_merge]
    stage_notes: Annotated[list[dict], operator.add]
    reviews: Annotated[list[dict], operator.add]   # {"stage", "action", "comments"}
    report: str


def select(files: dict, globs: list[str]) -> dict:
    """The files matching any of `globs` — the contract between two stages."""
    return {p: d for p, d in files.items() if any(fnmatch(p, g) for g in globs)}
