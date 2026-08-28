"""Tools private to the writer.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over the
# corpus.
"""

from __future__ import annotations

from langchain_core.tools import tool


def _norm(s: str) -> str:
    """PDF extraction leaves ragged whitespace, so compare on a flattened copy —
    otherwise a correct quote fails because of a line break."""
    return " ".join(s.split()).lower()


def make_tools(corpus) -> list:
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

    return [verify_quote]
