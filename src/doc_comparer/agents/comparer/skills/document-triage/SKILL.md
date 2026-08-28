---
name: document-triage
description: How to find out what a long PDF is and locate the passages that answer a question, without reading it front to back — front-matter triage, search-then-read, and the vocabulary problem. Read this before your first read_document call.
---

# Document triage

Policy documents run to hundreds of pages, most of which are irrelevant to any
given question. Reading one front to back burns the context window on
boilerplate and leaves nothing for the comparison. Triage first, then read
narrowly.

## Step 1 — establish what the document *is*

Read the first three to five pages, and the last two if the front matter is
thin. You are looking for five facts, and they are almost always there:

- **Issuer** — which body published it. A national regulator, a standards
  organisation and a trade association carry very different weight.
- **Date** — publication or revision. Documents in a corpus are often responding
  to each other, and the order matters.
- **Status** — binding regulation, voluntary framework, guidance, or a draft
  under consultation. This is the single most load-bearing fact about a policy
  document, and it is the one most often left out of comparisons.
- **Stated scope** — who it applies to, and what it explicitly excludes. The
  exclusions are usually more informative than the inclusions.
- **Structure** — is there a table of contents, numbered articles, annexes? That
  tells you how to address a passage later.

If a document turns out not to address the corpus's subject matter at all, that
is a finding. Say so early rather than manufacturing answers from it.

## Step 2 — search to locate, read to understand

For each question, run `search_documents` with two or three phrasings, look at
which pages cluster, then `read_document` those pages plus one either side.
Context lives at the edges of a passage: a definition on the page before, a
carve-out on the page after.

    search_documents("risk (tier|category|classification)", name="EU-AI-Act")
    -> EU-AI-Act p.30: ... classification rules for high-risk AI systems
    -> EU-AI-Act p.31: ... shall be considered high-risk where ...
    read_document("EU-AI-Act", 29, 33)

`search_documents` takes a regex and is case-insensitive, so alternation does
several phrasings in one call. Scope it with `name=` when you only care about
one document; leave `name` empty to see how the whole corpus treats a term.

## Step 3 — mind the vocabulary problem

Different bodies name the same concept differently, and a search that matches
nothing is weak evidence. Before recording "does not address", try:

- the **synonym** — audit / conformity assessment / third-party evaluation
- the **actor** — provider / developer / deployer / operator
- the **obligation verb** — shall / must / is required to / is expected to
- the **section heading** — search for `transparency` as a heading, not a word

A binding regulation and a voluntary framework also differ in register: the
regulation says "shall", the framework says "organisations may consider".
Searching for one register's vocabulary in the other's document finds nothing
even where the substance matches.

## Budget

`read_document` is capped (see the truncation notice in its output, which tells
you the `start_page` to continue at). Treat that cap as a hint: if you are
paging through a document in blocks, you have stopped triaging and started
reading it front to back. Go back to search.

Record what you skipped and why. A note saying "did not read Annexes IV-IX,
which cover conformity documentation" is useful; silently skipping them is not.
