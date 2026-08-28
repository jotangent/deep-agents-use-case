"""Tools private to the comparer.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over the
# corpus.
"""

from __future__ import annotations

import re

from langchain_core.tools import tool

# A heading: a short line, no terminal sentence punctuation, often numbered.
_HEADING = re.compile(r"^\s*(\d+(\.\d+)*\.?\s+)?[A-Z][^.!?]{3,70}\s*$")


def make_tools(corpus) -> list:
    @tool
    def document_outline(name: str, pages: int = 12) -> str:
        """Candidate headings from the front of a document, so you can see what
        it covers without reading it. Use this in the SURVEY step, before
        read_document — it is far cheaper. Returns `p.<n>: <heading>` lines."""
        try:
            doc = corpus.resolve(name)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

        found = [f"p.{n}: {line.strip()}"
                 for n, text in enumerate(corpus.docs[doc][:pages], 1)
                 for line in text.splitlines() if _HEADING.match(line)]
        if not found:
            return (f"No headings found in the first {pages} pages of {doc} — "
                    "it may be scanned or unusually formatted. Use read_document.")
        return "\n".join(found[:60])

    return [document_outline]
