"""Tools private to doc-analyst.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over the
# corpus.
"""

from __future__ import annotations


# ── tools that need the corpus ────────────────────────────────────────────────
# (none)


# ── tools that need nothing ───────────────────────────────────────────────────
# (none)


# ── the agent's tool surface ──────────────────────────────────────────────────

def make_tools(corpus) -> list:
    """doc-analyst has no tools of its own, and returning an empty list is what
    keeps it that way: build_agent leaves the `tools` key out of the subagent
    spec entirely, so it INHERITS the comparer's tools — including the scratchpad
    tools it needs to write notes, and document_outline.

    A non-empty list here OVERRIDES that inheritance. Check what the subagent
    still has before you do it.
    """
    return []
