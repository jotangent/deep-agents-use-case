"""Corpus tests. No model, no Databricks, no Azure, no network.

    pytest -q tests/test_corpus.py

Covers PDF extraction, page citations — the thing the whole project rests on,
because a policy claim without a page number is unusable. The tools that wrap
it belong to the agents that own them, and are tested in test_agents.py.

Cannot cover: whether an endpoint responds, or whether a real model produces a
good comparison. Those need your workspace.
"""

from __future__ import annotations

import pytest

from doc_comparer.config import REPO_ROOT
from doc_comparer.corpus import Corpus


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    folder = REPO_ROOT / "sample_docs"
    if not list(folder.glob("*.pdf")):
        pytest.skip("no PDFs in sample_docs/ — drop a few there to run the corpus tests")
    return Corpus(folder, {"max_read_pages": 3, "max_results": 5})


def test_documents_load_with_page_counts(corpus):
    assert corpus.docs
    listing = corpus.listing()
    for name, pages in corpus.docs.items():
        assert f"{name} — {len(pages)} pages" in listing


def test_read_emits_page_citations(corpus):
    name = next(iter(corpus.docs))
    out = corpus.read(name, 1, 1)
    assert f"--- {name} p.1 ---" in out
    assert "pages 1-1 of" in out


def test_read_truncates_and_says_how_to_continue(corpus):
    name = max(corpus.docs, key=lambda n: len(corpus.docs[n]))
    if len(corpus.docs[name]) <= 3:
        pytest.skip("no document long enough to truncate")
    out = corpus.read(name, 1, 0)
    assert "TRUNCATED at 3 pages" in out
    assert "start_page=4" in out
    assert "UNVERIFIED" in out


def test_read_past_end_is_explained_not_crashed(corpus):
    name = next(iter(corpus.docs))
    assert "past the end" in corpus.read(name, 9999)


def test_search_returns_doc_and_page(corpus):
    hits = corpus.search(r"\w+")
    assert " p." in hits.split("\n")[0]


def test_search_can_scope_to_one_document(corpus):
    if len(corpus.docs) < 2:
        pytest.skip("need 2+ documents")
    first, second = list(corpus.docs)[:2]
    out = corpus.search(r"\w+", name=first)
    assert second not in out


def test_empty_search_warns_against_concluding_absence(corpus):
    out = corpus.search("zzzznotpresentzzzz")
    assert "No matches" in out
    assert "try synonyms" in out


def test_unknown_document_lists_alternatives(corpus):
    with pytest.raises(ValueError, match="No document named"):
        corpus.resolve("does-not-exist")


def test_name_resolution_is_forgiving(corpus):
    name = next(iter(corpus.docs))
    assert corpus.resolve(name) == name
    assert corpus.resolve(f"{name}.pdf") == name
    assert corpus.resolve(name.lower()) == name


def test_empty_folder_is_reported_not_crashed(tmp_path):
    """The app catches this and asks for another folder."""
    with pytest.raises(ValueError, match="No PDFs in"):
        Corpus(tmp_path, {})

