# Architecture

A parent LangGraph whose nodes are deep agents. Seven modules of mechanism, one
directory per agent, and a Streamlit front end.

The organising rule: **an agent is a directory.** Everything the `comparer` is —
its prompts, its globs, its skills, its tools, its subagent — lives in
`agents/comparer/`. Nothing outside `agents/` names a stage except `graph.py`,
which wires the graph by hand, and that is deliberate.

---

## 1. The three layers

| Layer | Where | What it is |
|---|---|---|
| Agent harness | `deepagents`, in the lockfile | The agent loop, the scratchpad filesystem, tool dispatch, subagent delegation, `SkillsMiddleware`. Not ours. |
| One agent | `agents/<name>/` | Everything that agent is. Prompts, globs, skills, tools, subagents. |
| Everything else | the seven modules | What assembles an agent, runs the stages in order, and shows you the run. Names no agent. |

```
              front ends        app.py              draw.py
                                     \                 /
              orchestration     graph.py · config.py · renderer.py
                                     \                 /
              one agent         agents/comparer/   agents/writer/
                                agent.yaml · prompt.md · tools.py ·
                                skills/ · subagents/
                                     \                 /
              plumbing          agent.py · corpus.py · skills.py · model.py
                                                +
                                deepagents  (the agent loop, in the lockfile)
```

---

## 2. The flow

```mermaid
flowchart TD
    START(["START"])
    ingest["<b>ingest</b><br/><i>built in</i><br/>folder + page counts"]
    START --> ingest
    stage_comparer["<b>comparer</b><br/>writes /survey.md, /questions.md,<br/>/notes/*, /handoff.md"]
    ingest --> stage_comparer
    sub_comparer_doc_analyst("<b>doc-analyst</b><br/>subagent<br/><i>document-triage,<br/>evidence-citations</i>")
    stage_comparer -.->|task| sub_comparer_doc_analyst
    sub_comparer_doc_analyst -.-> stage_comparer
    skills_comparer[/"skills<br/>• document-triage<br/>• handoff-notes"/]
    skills_comparer -.-> stage_comparer
    gate_comparer{{"<b>review_compare</b><br/>human review"}}
    stage_comparer --> gate_comparer
    gate_comparer -- "revise" --> stage_comparer
    stage_writer["<b>writer</b><br/>writes /COMPARISON.md"]
    gate_comparer -- "/survey.md, /questions.md, /notes/*,<br/>/handoff.md" --> stage_writer
    skills_writer[/"skills<br/>• comparison-report<br/>• evidence-citations"/]
    skills_writer -.-> stage_writer
    gate_writer{{"<b>review_report</b><br/>human review"}}
    stage_writer --> gate_writer
    gate_writer -- "revise" --> stage_writer
    END_(["END"])
    gate_writer --> END_
```

`python draw.py` regenerates that from `STAGES` and the config, so it cannot
drift from what runs. `--png` / `--svg` need Node; the `.mmd` needs nothing.

`ingest` is built in — it is the one node that is mechanism rather than
behaviour. It records the folder and the page counts and nothing else.

---

## 3. The seven modules

```
src/doc_comparer/
  config.py    paths, config.yaml + every agent dir -> one dict, tracing
  corpus.py    PDFs as pages in memory, plus list/read/search as tools
  skills.py    read a SKILL.md, mount it per owner into a scratchpad
  model.py     databricks | azure_openai -> a chat model
  agent.py     the AGENTS table and the one create_deep_agent call
  graph.py     FlowState, the reducers, the nodes, the gates, streaming
  renderer.py  the live view: plans, tool calls, delegations, files
  agents/      one directory per agent
```

### `config.py`

`config.yaml` plus one directory per agent go in; one merged dict comes out.
Keeping that shape fixed is what lets `graph.py`, `draw.py` and `app.py` stay
indifferent to how many files it took to build:

```
cfg["model"] ["docs"] ["run"] ["review"] ["langsmith"] ["question"]
cfg["agents"][role]["system_prompt"] ["task_prompt"] ["reads"] ["writes"]
                   ["skills"] ["model"] ["subagents"] ["subagent_dirs"] ["report"]
```

Values are **literal**. There is no `${VAR}` substitution: credentials were
never in the YAML anyway, and `model.py` and the LangChain SDKs read
`DATABRICKS_TOKEN`, `AZURE_OPENAI_API_KEY` and `LANGSMITH_API_KEY` from the
environment themselves. `.env` is loaded at load time so they are there when
they do. The one config value that must come from the environment,
`AZURE_OPENAI_MODEL`, is read in `model.py`, at the one place that uses it.

Validation happens here, at load time, because a typo would otherwise surface
minutes into a paid run: a missing prompt, a subagent missing a required key, a
skill name with no folder behind it. Each error names the agent and the path.

`agents_dir` is injectable so a test can point the loader at a throwaway tree.
Skills resolve inside it, so that one argument relocates the whole lot.

### `corpus.py`

A folder of PDFs, extracted once, held as pages in memory. Pure: no model, no
network. Page numbers are preserved because a policy claim without a page is
unusable. A corrupt or image-only PDF becomes a one-page note rather than
killing the run, and `list_documents` reports how many pages had no extractable
text. The three tools return errors **as text**, so the model can read the
message and correct itself instead of dying.

### `skills.py`

A skill is a folder with a `SKILL.md`. `SkillsMiddleware` lists its name and
description in the system prompt and reads the body only on demand — progressive
disclosure, so a 100-line procedure costs two lines of context until it applies.

Nothing here parses frontmatter. `SkillsMiddleware` re-parses it out of the
mounted file, so `SKILL.md` is mounted verbatim and all this module needs is a
folder name and the text.

Skills resolve **per owner**, against that owner's own folder:

```
agents/<role>/skills/<name>/SKILL.md
agents/<role>/subagents/<dir>/skills/<name>/SKILL.md
```

There is no merged library and no `shared/`. Two owners wanting the same skill
keep two copies — `evidence-citations` exists twice. That is the price of an
agent directory that lifts out whole, and it is cheaper than a lookup table
plus a duplicate-name error.

The subagent's *spec name* is hyphenated (`doc-analyst`); its *directory* is not
(`doc_analyst`). `config.py` records the mapping as `subagent_dirs` **on the
agent** — never on the subagent spec, because anything left on a spec is passed
straight to `create_deep_agent`, which would reject the unknown key.

### `model.py`

One function, two branches. No `temperature` or `max_tokens`: reasoning models
reject an explicit temperature on both providers, and an endpoint or deployment
name does not reveal which kind you have, so both stay at the model's defaults.

deepagents has no native `"databricks:"` provider string
([#2262](https://github.com/langchain-ai/deepagents/issues/2262)), so both
branches return an instance rather than a string.

### `agent.py`

The one `create_deep_agent` call in the project, plus the table it reads:

```python
AGENTS = {
    "comparer": {"tools": comparer_tools.make_tools,
                 "subagent_tools": {"doc-analyst": doc_analyst_tools.make_tools}},
    "writer":   {"tools": writer_tools.make_tools, "subagent_tools": {}},
}
```

Everything that differs between agents arrives as data: prompts, globs, skills
and the model override from the merged config, tools from the table. There is no
per-agent `build()` and no `middleware` key — when one agent needs its own
middleware, that is the moment to add the key, not before.

Every `tools.py`, agent and subagent alike, exports `make_tools(corpus) -> list`.
A factory rather than a static list, because a static list can never hold a tool
that needs the corpus, and both example tools do.

### `graph.py`

The state, the reducers, the nodes, the gates and the streaming. `FlowState` is
what crosses a stage boundary and nothing more — the Corpus is deliberately
absent, being megabytes of PDF text that would land in every checkpoint.
`folder` is enough to rebuild it, with no model and no network.

The shape is spelled out in `build_flow` rather than read off the config, so a
branch, a loop or a fan-out is an edge you add there rather than config syntax
you have to invent.

### `renderer.py`

Fed `(namespace, mode, payload)` by `graph.stream(..., subgraphs=True)`. The
plan comes from `todos`, scratchpad lines from `files`, and indent depth from
the namespace — so an indented line is literally work happening inside a
subagent's isolated context. `app.py` subclasses it to paint Streamlit slots
instead of printing.

---

## 4. How a stage hands off

**The scratchpad is the handoff. Never the message list.**

Each stage is invoked with a *fresh* conversation plus the files its `reads`
globs select, and only the files its `writes` globs claim cross to the next
stage. That is what deepagents already does for its own subagents, one level up.

```
comparer  reads: []
          writes: /survey.md /questions.md /notes/* /handoff.md
writer    reads:  /survey.md /questions.md /notes/* /handoff.md
          writes: /COMPARISON.md          report: /COMPARISON.md
```

A file the agent writes but `writes` does not claim — `/scratch.md` in the tests
— never leaves the stage. `report:` names the file the flow lifts into parent
state when the stage finishes.

Stage boundaries are checkpointed, so when the write stage fails, resuming the
same `thread_id` picks up after `comparer` without re-reading a single PDF.

**On a revise** the stage is re-invoked with its own previous `writes` seeded
back in, plus `review.revision_prompt` with the human's comments substituted.
The seeding is not optional: `comparer` has `reads: []`, so without it the stage
would be asked to revise a draft it cannot see.

---

## 5. The traps

These are the four that cost real debugging time. Each has a test.

**A subagent that is given `tools` stops inheriting.** Omitting the key makes a
subagent inherit its parent's tools — including the scratchpad tools it needs to
write notes at all. `tools: []` does not add nothing; it *strips* them. So
`build_agent` checks `make_tools(corpus)` for emptiness before setting the key,
and `doc_analyst/tools.py` returns `[]` precisely to keep the key absent.

**A skill only exists if it is mounted.** `create_deep_agent(skills=[...])` takes
*source paths*, not content, and `SkillsMiddleware` re-parses each `SKILL.md`
out of the state backend to build the prompt list. So the files have to be in
the agent's `files` at invoke time — `skill_files(cfg, role)` does that, and the
flow calls it at the seam. Mount a body with its frontmatter stripped and every
skill is silently skipped as "no valid YAML frontmatter found". Also
`skills=None`, not `skills=[]`, for an agent with none: an empty source list
still prints a Skills System block telling the model to go create some.

**Nothing expensive may share a node with `interrupt()`.** LangGraph re-executes
a node from the top when you resume it. A gate living at the end of `deep_node`
would re-run the entire deep agent every time somebody pressed Approve. That is
the whole reason each gate is its own tiny node: here, running twice costs a
dict comprehension.

**The checkpointer belongs to the parent.** Each agent inherits it as a
subgraph. Passing one to `create_deep_agent` as well opens a second namespace.

One more, cheaper: **`write_todos` is opt-in.** A bare `create_deep_agent()`
gives you the filesystem tools and `task` but not `write_todos` — it comes from
`TodoListMiddleware` in `langchain.agents.middleware`. Without it there is no
plan to render and the PLAN panel stays blank forever.

---

## 6. Adding things

**A tool** — a `@tool` function inside `make_tools` in that agent's `tools.py`,
and a line in its `prompt.md`. A tool the prompt never mentions rarely gets
called. Note that a tool sees only its own arguments: it cannot read the
scratchpad, so it takes what it needs as parameters or closes over the corpus.

**A skill** — a folder in the owner's `skills/` plus its name in that owner's
`agent.yaml` or `subagent.yaml`. No code.

**A subagent** — a directory under the parent's `subagents/`, its name in the
parent's `subagents:` list, and an entry in that agent's `subagent_tools` if it
needs private tools. It appears on the parent's `task` tool automatically.

**A stage** — a directory under `agents/`, an entry in the `AGENTS` table, and a
node plus an edge in `build_flow`. Nothing else: `deep_node` is generic, so the
new stage gets the same fresh conversation, reads/writes contract, skill
mounting and checkpointing as the other two. A test builds exactly this
three-stage graph and runs it end to end, using a plain table entry and no new
Python at all.

Giving it a gate of its own is three more lines, and the same three every time —
a node, an edge in, a conditional edge out. `gate_node` reads the role's
`writes` for what to show and the next role's `reads` for what may be edited, so
neither line names a file.

---

## 7. Testing

`pytest -q` — no model, no workspace, no network. Every test drives the **real**
graph, the real deep agents, the real middleware and the real reducers; the only
thing faked is the model's replies, and at the gates, the human.

```
tests/helpers.py      Scripted / Capturing / Binding models, corpora
tests/test_config.py  the merged shape, validation, the Azure rules
tests/test_corpus.py  extraction, page-accurate citations, truncation
tests/test_skills.py  per-owner lookup, the mount, config-time validation
tests/test_agents.py  what each agent is built with, its skills, its tools
tests/test_graph.py   the stage contract, resuming, and the review gates
```

The corpus tests read PDFs from a `docs/` folder at the repo root and skip if it
is empty.
