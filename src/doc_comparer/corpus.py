"""The document corpus: a folder of PDFs, read-only. No model, no network.

The app half of the pattern, and the resource an agent's tools close over. It
exposes no tools of its own — each agent wraps these methods itself, with
docstrings written for its own job, in its own tools.py.
"""

from __future__ import annotations

import re
from pathlib import Path


class Corpus:
    """A folder of PDFs, extracted once and held as pages in memory.

    Pure and testable: no model, no network. Page numbers are preserved so the
    agent can cite `NIST-AI-RMF p.14` — a policy claim without a page is
    unusable.
    """

    def __init__(self, folder: str | Path, cfg: dict | None = None):
        cfg = cfg or {}
        self.folder = Path(folder).expanduser().resolve()
        if not self.folder.is_dir():
            raise ValueError(f"Document folder not found: {self.folder}")
        self.max_page_chars = cfg.get("max_page_chars", 4000)
        self.max_read_pages = cfg.get("max_read_pages", 25)
        self.max_results = cfg.get("max_results", 60)
        self.docs: dict[str, list[str]] = {}
        self._load()

    def _load(self) -> None:
        from pypdf import PdfReader

        pdfs = sorted(self.folder.glob("*.pdf"))
        if not pdfs:
            raise ValueError(f"No PDFs in {self.folder}")
        for path in pdfs:
            try:
                reader = PdfReader(str(path))
                pages = []
                for page in reader.pages:
                    text = (page.extract_text() or "").strip()
                    pages.append(text[:self.max_page_chars])
                self.docs[path.stem] = pages
            except Exception as e:  # noqa: BLE001
                # A corrupt or image-only PDF should not kill the whole run.
                self.docs[path.stem] = [f"[could not extract text: {e}]"]

    def resolve(self, name: str) -> str:
        """Accept a stem, a filename, or a unique case-insensitive prefix."""
        if not (name or "").strip():
            raise ValueError("document name is required")
        key = name.strip().removesuffix(".pdf")
        if key in self.docs:
            return key
        matches = [d for d in self.docs if d.lower() == key.lower()] or \
                  [d for d in self.docs if key.lower() in d.lower()]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(f"No document named {name!r}. Available: {', '.join(self.docs)}")
        raise ValueError(f"{name!r} is ambiguous — matches: {', '.join(matches)}")

    # -- operations --

    def listing(self) -> str:
        lines = []
        for name, pages in self.docs.items():
            empty = sum(1 for p in pages if not p.strip())
            note = f"  ({empty} pages had no extractable text)" if empty else ""
            lines.append(f"{name} — {len(pages)} pages{note}")
        return "\n".join(lines)

    def read(self, name: str, start_page: int = 1, end_page: int = 0) -> str:
        doc = self.resolve(name)
        pages = self.docs[doc]
        total = len(pages)
        start = max(1, start_page or 1)
        if start > total:
            return f"{doc} has {total} pages; start_page={start} is past the end."
        end = min(end_page or total, total)
        cut = False
        if end - start + 1 > self.max_read_pages:
            end, cut = start + self.max_read_pages - 1, True

        out = [f"# {doc} (pages {start}-{end} of {total})"]
        for i in range(start, end + 1):
            body = pages[i - 1] or "[no extractable text on this page]"
            out.append(f"\n--- {doc} p.{i} ---\n{body}")
        if cut:
            out.append(
                f"\n... TRUNCATED at {self.max_read_pages} pages. Continue at "
                f"start_page={end + 1}. Anything you infer about unread pages "
                "must be marked UNVERIFIED."
            )
        return "\n".join(out)

    def search(self, query: str, name: str = "") -> str:
        if not (query or "").strip():
            raise ValueError("query is required")
        try:
            rx = re.compile(query, re.IGNORECASE)
        except re.error as e:
            raise ValueError(f"Invalid regex {query!r}: {e}") from e

        targets = [self.resolve(name)] if (name or "").strip() else list(self.docs)
        hits = []
        for doc in targets:
            for n, text in enumerate(self.docs[doc], 1):
                for line in text.splitlines():
                    if rx.search(line):
                        hits.append(f"{doc} p.{n}: {line.strip()[:200]}")
                        if len(hits) >= self.max_results:
                            return "\n".join(hits) + \
                                   f"\n... TRUNCATED at {self.max_results} matches."
        if not hits:
            scope = f" in {targets[0]}" if len(targets) == 1 else " across the corpus"
            return (f"No matches for {query!r}{scope}. Note this is evidence the "
                    "phrasing is absent, not that the concept is — try synonyms "
                    "before concluding the document does not address it.")
        return "\n".join(hits)

