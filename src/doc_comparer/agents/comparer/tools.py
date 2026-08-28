"""Tools private to the comparer.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over the
# corpus.
"""

from __future__ import annotations


def make_tools(corpus) -> list:
    """This agent's own tools. Ignore `corpus` if you don't need it."""
    return []
