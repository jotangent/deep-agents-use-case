---
name: evidence-citations
description: How to cite document text so a reader can check it — page-accurate citations, the UNVERIFIED prefix, and the difference between a document being silent and a document disagreeing. Read this before writing any claim about what a document says.
---

# Evidence and citations

A comparison of policy documents is only worth reading if every claim in it can
be checked. That means each claim carries the document and the page it came
from, and nothing that could not be checked is stated as if it could.

## The citation format

Cite as `<document-name> p.<n>`, using the document name exactly as
`list_documents()` returns it and the page number exactly as it appears in the
`--- <name> p.<n> ---` marker in `read_document` output.

    Risk tiers are defined by intended use (EU-AI-Act p.31).
    Both frameworks require post-deployment monitoring
    (NIST-AI-RMF p.24; EU-AI-Act p.61).

A page range is fine when a point genuinely spans pages: `p.31-33`. A citation
without a page is not a citation.

## Never cite a page you have not read

`search_documents` returns `<doc> p.<n>: <line>` — a matching line, not the
page. That line is enough to *find* the passage, never enough to *characterise*
it. A single line torn out of context is the most reliable way to misreport what
a document says.

So: search to locate, then `read_document(name, start_page, end_page)` on the
pages the hits point at, and cite from what you read. The same applies to a
citation you found in someone else's notes — if you are going to lean on it,
open the page yourself first.

## UNVERIFIED

Prefix any statement you could not confirm in the text with `UNVERIFIED:`.

    UNVERIFIED: the framework appears to postdate the EU proposal, but the
    document carries no publication date on the pages that extracted.

This includes inferences from surrounding text, anything read off a page that
extracted as empty, and anything you know from outside the corpus. Real
knowledge that is not in the documents is still not evidence about the
documents.

## Silence is not disagreement

This is the failure mode that produces confident nonsense, and it is worth
being deliberate about.

| What you found | How to report it |
|---|---|
| Document says X; other says not-X | **Disagreement** — cite both |
| Document says X; other never raises the topic | **Silence** — "does not address" |
| Document says X; other says something adjacent | Read further before deciding |
| Neither addresses it | A **gap** in the corpus, worth naming |

"Does not address" is a complete and useful answer. A document that is silent on
enforcement is not thereby opposed to enforcement, and reporting it that way
invents a dispute that does not exist.

Before concluding a document is silent, try synonyms. Policy texts rename the
same concept freely — "risk tier" / "risk category" / "level of risk";
"provider" / "developer" / "deployer"; "audit" / "conformity assessment" /
"third-party evaluation". A no-match result from `search_documents` is evidence
that a *phrasing* is absent, not that the *concept* is.

## What extraction failure means

A page that comes back `[no extractable text on this page]` is a page nobody
read — usually a scan, a diagram, or a table image. It is not an empty page.

Record which pages those were and which questions they leave open, rather than
answering from the pages either side of the gap. If a whole document extracted
as empty, say so plainly; it means the corpus cannot answer anything about it.
