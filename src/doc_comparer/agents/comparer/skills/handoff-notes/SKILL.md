---
name: handoff-notes
description: How to write notes for an agent that cannot see your conversation — what has to be written down, and the four things a handoff must record. Read this before writing /handoff.md or any file another stage will consume.
---

# Handoff notes

The agent that reads your notes starts from an empty conversation. It did not
see the survey, the delegations, the subagents' return values, or the moment you
noticed two documents were describing the same thing under different names.
Anything you noticed and did not write down is simply lost.

That is the whole discipline: **the scratchpad is the only channel.** Not the
message list, not the return value, not context that "obviously" carries over.

## Write for a reader with no memory of you

Two habits do most of the work:

- **Name things fully.** "the second document" means nothing downstream; write
  `NIST-AI-RMF`. "the earlier question" means nothing; write out the question.
- **Say where it came from.** A claim in your notes with a page citation can be
  checked by whoever reads it. Without one, they either trust you or redo your
  work, and both are bad outcomes.

## The four things a handoff must record

An empty section is fine — write the heading and `none` underneath. A *missing*
section reads as "I did not check", which is worse than "nothing found".

### Open disputes

Where two sources disagree about the same document or the same question. Name
the disagreement precisely enough that the reader can go to the source and
settle it — the document, the pages, and what each side claims.

    ## Open disputes
    - alpha's notes say EU-AI-Act p.31 sets three risk tiers; beta's notes say
      four, citing p.33. Both pages are in the classification chapter.
      -> read EU-AI-Act pp.30-34 and settle it.

A dispute you pass on unresolved is a task. A dispute you pass on *vaguely* is a
research project.

### Off-topic

Documents that turned out not to address the subject matter after all, and how
you know. Without this the reader will hunt for content that is not there.

### Extraction gaps

Pages or whole documents that would not extract, and which questions that leaves
unanswerable. This is what stops a gap in the PDF being reported as a gap in the
policy.

### Watch out for

Anything else the reader would otherwise have to rediscover by reading
everything again: a document that renames a concept, a section that looks
relevant and is not, an annex that carries the real obligations, a date that
changes how two documents relate.

## Before you finish

Re-read your own handoff as if you had never seen the documents. Every proper
noun resolvable? Every dispute actionable? Every gap attributed to a cause? If
not, the next stage pays for it — and it cannot ask you.
