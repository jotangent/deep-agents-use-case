---
name: comparison-report
description: The structure and conventions of the final comparison report — section by section, how to build the at-a-glance table, how to settle a dispute against the source, and what belongs under Limits. Read this before writing COMPARISON.md.
---

# Writing the comparison report

One report, built from notes you did not take, about documents you can still
read. That last part matters: you are not a summariser of notes. Where the notes
are uncertain, you are the one who can open the page and settle it.

## Settle the disputes first

Work through the handoff's open disputes *before* writing any prose. For each
one, go to the source with `read_document` or `search_documents` and decide.

A settled dispute is the most valuable thing in the report. Reporting both
positions side by side — "one analysis found three tiers, another found four" —
is not neutrality, it is unfinished work. The notes are not the evidence. The
document is the evidence.

If a dispute genuinely cannot be settled from the text, say so under **Limits**
and say what would settle it.

## Structure

    # Comparison: <topic>
    ## Documents
    ## At a glance
    ## Where they agree
    ## Where they diverge
    ## Gaps
    ## Limits

### Documents

A short table, one row per document: name, issuer, date, and status — binding,
voluntary, guidance, draft. Status is what lets a reader weigh everything below
it, and it belongs at the top rather than buried in prose.

| Document | Issuer | Date | Status |
|---|---|---|---|
| EU-AI-Act | European Parliament & Council | 2024-07 | Binding regulation |
| NIST-AI-RMF | NIST (US) | 2023-01 | Voluntary framework |

### At a glance

The comparison questions down the side, documents across the top. Each cell is a
few words, not a sentence — the table is for scanning, and the prose below is
where the nuance goes.

| Question | EU-AI-Act | NIST-AI-RMF |
|---|---|---|
| Risk classification | 4 tiers, by intended use (p.31) | 4 functions, no tiers (p.20) |
| Third-party audit | Required, high-risk (p.61) | Does not address |

Keep the cell vocabulary consistent: **"Does not address"** for silence, a short
position with a page for anything else. A reader should be able to spot the
disagreements by scanning one row.

### Where they agree

Substantive agreements only, each cited on both sides. Two documents both having
a section titled "Transparency" is not agreement; two documents both requiring
disclosure of training-data provenance is.

### Where they diverge

The heart of the report. For each divergence: what each document says, the
citation for both, and — briefly — why the difference exists where you can tell
(different legal status, different scope, different date). One short paragraph
each; do not let this become a list of everything that is not identical.

Distinguish a real disagreement from a difference in kind. A binding regulation
and a voluntary framework saying different things about enforcement may not be
in conflict at all; they are doing different jobs.

### Gaps

Topics *none* of the documents address, where the reader might reasonably expect
one to. This section is short and often the most useful thing in the report.

### Limits

What this comparison could not establish, plainly:

- pages or documents that would not extract, and which questions that leaves open
- documents that turned out to be off-topic
- questions the corpus cannot answer
- disputes you could not settle

A report with an honest Limits section is more useful than one that reads as
complete and is not. Do not drop the items the handoff named.

## Tone

Be concise. The table should be readable at a glance; the prose should say what
the table cannot. Every claim carries a citation — see the `evidence-citations`
skill for the format and for the silence-versus-disagreement rule, which matters
more here than anywhere else in the pipeline.
