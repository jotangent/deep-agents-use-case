"""Tools shared by every agent. Today: the document corpus."""

from __future__ import annotations

from .corpus import Corpus, make_doc_tools

__all__ = ["Corpus", "make_doc_tools"]
