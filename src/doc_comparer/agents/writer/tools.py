"""The writer's tools: a narrower corpus surface, plus quote verification.

No list_documents — its corpus is already in the system-prompt header, and not
having the tool is one fewer way for it to go re-survey instead of writing.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over a
# resource like the corpus.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool


def _guard(fn, *a):
    """Errors come back as text, not exceptions, so the model can read the
    message and correct itself rather than the run dying.

    Duplicated in every tools.py on purpose — see ARCHITECTURE.md.
    """
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def _norm(s: str) -> str:
    """PDF extraction leaves ragged whitespace, so compare on a flattened copy —
    otherwise a correct quote fails because of a line break."""
    return " ".join(s.split()).lower()


# ── tools that need the corpus ────────────────────────────────────────────────
# Built inside a function because they close over a resource that only exists at
# run time — the folder is chosen when the run starts.

def _corpus_tools(corpus) -> list:
    @tool
    def read_document(name: str, start_page: int = 1, end_page: int = 0) -> str:
        """Read a document's text with page markers. Use this to SETTLE a dispute
        named in /handoff.md — go to the pages the notes cite and check them
        yourself. The document is the evidence, not the notes."""
        return _guard(corpus.read, name, start_page, end_page)

    @tool
    def search_documents(query: str, name: str = "") -> str:
        """Regex-search the corpus. Returns `<doc> p.<n>: <line>` — exactly the
        citation format the report needs."""
        return _guard(corpus.search, query, name)

    @tool
    def verify_quote(name: str, page: int, text: str) -> str:
        """Check a quote really appears on the page you are about to cite.

        Call this before writing any verbatim quote or any claim that leans on
        exact wording. Returns OK, the page it is actually on, or NOT FOUND — in
        which case do not cite it."""
        try:
            doc = corpus.resolve(name)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

        pages = corpus.docs[doc]
        needle = _norm(text)
        if not needle:
            return "ERROR: text is required"
        if not 1 <= page <= len(pages):
            return f"ERROR: {doc} has {len(pages)} pages; {page} is out of range."
        if needle in _norm(pages[page - 1]):
            return f"OK — found on {doc} p.{page}."

        hits = [i for i, p in enumerate(pages, 1) if needle in _norm(p)]
        if hits:
            return (f"NOT on p.{page}. It is on {doc} p.{hits[0]}"
                    f"{' (and others)' if len(hits) > 1 else ''}. "
                    "Correct the citation.")
        return (f"NOT FOUND anywhere in {doc}. Do not cite this as a quote — "
                "either you are paraphrasing, or it came from another document.")

    return [read_document, search_documents, verify_quote]


# ── tools that need nothing ───────────────────────────────────────────────────

@tool
def current_time(timezone: str = "Asia/Manila") -> str:
    """The current date and time. Use this to date the report — do not guess
    today's date, and do not carry one over from a source document."""
    try:
        return datetime.now(ZoneInfo(timezone)).strftime("%Y-%m-%d %H:%M %Z")
    except Exception as e:  # noqa: BLE001
        return f"ERROR: unknown timezone {timezone!r} ({e})"


# ── the agent's tool surface ──────────────────────────────────────────────────

def make_tools(corpus) -> list:
    """Everything this agent can call."""
    return [
        *_corpus_tools(corpus),
        current_time,
    ]
