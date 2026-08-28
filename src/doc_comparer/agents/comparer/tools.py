"""The comparer's tools: the full corpus surface plus its own outline helper.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over a
# resource like the corpus.
"""

from __future__ import annotations

import re

from langchain_core.tools import tool

# A heading: a short line, no terminal sentence punctuation, often numbered.
_HEADING = re.compile(r"^\s*(\d+(\.\d+)*\.?\s+)?[A-Z][^.!?]{3,70}\s*$")


def _guard(fn, *a):
    """Errors come back as text, not exceptions, so the model can read the
    message and correct itself rather than the run dying.

    Duplicated in every tools.py on purpose — see ARCHITECTURE.md.
    """
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


# ── tools that need the corpus ────────────────────────────────────────────────
# Built inside a function because they close over a resource that only exists at
# run time — the folder is chosen when the run starts.

def _corpus_tools(corpus) -> list:
    @tool
    def list_documents() -> str:
        """List the documents with page counts. Call this first — it gives you
        the exact names the other tools expect."""
        return _guard(corpus.listing)

    @tool
    def read_document(name: str, start_page: int = 1, end_page: int = 0) -> str:
        """Read a document's text with page markers so you can cite `<name> p.14`.
        In the SURVEY step read only the opening pages — the analysts do the deep
        reading."""
        return _guard(corpus.read, name, start_page, end_page)

    @tool
    def search_documents(query: str, name: str = "") -> str:
        """Regex-search the corpus. Returns `<doc> p.<n>: <line>`. Leave `name`
        empty to search everything, or set it to search one document."""
        return _guard(corpus.search, query, name)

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

    return [list_documents, read_document, search_documents, document_outline]


# ── tools that need nothing ───────────────────────────────────────────────────
# (none yet — a plain module-level @tool goes here)


# ── the agent's tool surface ──────────────────────────────────────────────────

def make_tools(corpus) -> list:
    """Everything this agent can call."""
    return [
        *_corpus_tools(corpus),
    ]
