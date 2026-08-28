# Architecture

A parent LangGraph whose nodes are deep agents.

**This repo is a pattern, not a product.** The document comparer is the worked
example. The test applied to every decision here was: *how much would you
rewrite to point this at a different domain?*

## The split

| Framework — copy this into a new project | App — the worked example |
|---|---|
| `config.py` config.yaml + agent dirs → one merged dict | `corpus.py` a folder of PDFs, read-only |
| `model.py` provider → chat model | `agents/**` prompts, skills, tools, subagents |
| `skills.py` read a `SKILL.md`, mount it per owner | `config.yaml`, `app.py`, `draw.py` |
| `agent.py` the one `create_deep_agent` call | |
| `renderer.py` the live view | |
| `graph.py` **above the app banner** — `FlowState`, reducers, deep/gate nodes, streaming | `graph.py` **below it** — the corpus tools, the header, the wiring |
| **748 lines, and not one domain word** | **245 lines** |

`graph.py` is the one file the split runs *through* rather than around. Its top
half is mechanism — how a deep agent becomes a node, how the scratchpad hands
off — and its bottom half is this application: which nodes, in what order. A
banner comment marks the line, and the app's imports sit below it with the rest
of the app, so nothing above the line can reach the corpus even by accident.

`tests/test_boundary.py` enforces the left column: no `corpus`, `document`,
`pdf`, `page`, `comparer`, `writer` or `analyst` appears in those five files or
in `graph.py` above the banner, comments and docstrings included. To point this
at a new domain you write a resource class, the bottom half of a `graph.py` and
an `agents/` tree, and touch none of the five.

The second organising rule: **an agent is a directory.** Everything the
`comparer` is — prompts, globs, skills, tools, its subagent — lives in
`agents/comparer/`. Nothing outside `agents/` names a stage except `graph.py`.

---

## 1. The flow

![the flow](flow.png)


`python draw.py` regenerates that from `STAGES` and the config, so it cannot
drift from what runs: it writes `flow.mmd`, and `--png` / `--svg` render it if
you have Node. The `.mmd` renders anywhere Mermaid does.

`ingest` is built in — the one node that is mechanism rather than behaviour. It
records the folder and the page counts, and nothing else.

---

## 2. The eight modules

```
src/doc_comparer/
  __init__.py  a docstring. No re-exports — see below
  config.yaml  what the app does — docs, run, review, question
  ── framework ─────────────────────────────────────────────────
  config.py    paths, config.yaml + every agent dir -> one dict, tracing
  model.py     databricks | azure_openai -> a chat model
  skills.py    read a SKILL.md, mount it per owner into a scratchpad
  agent.py     the one create_deep_agent call
  renderer.py  the live view: plans, tool calls, delegations, files
  ── both ──────────────────────────────────────────────────────
  graph.py     framework above the app banner: FlowState, the reducers,
               the nodes, the gates, streaming
               app below it: the corpus tools, the prompt header, the wiring
  ── app ───────────────────────────────────────────────────────
  corpus.py    PDFs as pages in memory. No langchain, no @tool
  agents/      one directory per agent
```

`__init__.py` re-exports nothing on purpose: every caller imports from the
module that owns the thing, so which half it came from is visible at the import
line.

### `config.py`

`config.yaml` plus one directory per agent go in; one merged dict comes out.
Keeping that shape fixed is what lets `graph.py`, `draw.py` and `app.py` stay
indifferent to how many files it took to build:

```
cfg["docs"] ["run"] ["review"] ["question"]
cfg["agents"][role]["system_prompt"] ["task_prompt"] ["reads"] ["writes"]
                   ["skills"] ["model"] ["subagents"] ["subagent_dirs"] ["report"]
```

`cfg["agents"][role]["model"]` is a provider name → model name map, usually
empty.

Values are **literal** — no variable substitution. **Nothing about the
deployment is in the YAML at all:** which provider, its credentials, its default
model and tracing are read from the environment — `MODEL_PROVIDER`,
`DATABRICKS_*`, `AZURE_OPENAI_*`, `LANGSMITH_*` — by `model.py` and the
LangChain SDKs, and `.env` is loaded at load time so they are there when they
do. `config.yaml` holds four keys and says only what the app *does*; `.env` at
the repo root holds what a deployer changes. `setup_langsmith()` takes no
arguments for the same reason.

`load_config` calls `provider()` once, so a typo in `MODEL_PROVIDER` raises
there rather than at the first model call — and once the agents are known it
checks the same way that the active provider's default model name is set, but
only when some agent actually falls back to it.

Validation happens here, at load time, because a typo would otherwise surface
minutes into a paid run: a missing prompt, a subagent missing a required key, a
skill name with no folder behind it. Each error names the agent and the path.
`agents_dir` is injectable, and skills resolve inside it, so that one argument
relocates the whole lot for a test.

### `model.py`

`provider()` reads `MODEL_PROVIDER` (defaulting to `databricks`, because `.env`
is gitignored and a fresh clone has none) and `make_model(overrides)` builds for
it — two branches. `overrides` is one agent's `model:` map, provider name →
model name; whatever it does not name falls back to `DATABRICKS_ENDPOINT` /
`AZURE_OPENAI_DEPLOYMENT`. A name **per provider**, not a bare string, because
`databricks-claude-sonnet-4-5` means nothing to Azure and flipping
`MODEL_PROVIDER` alone has to keep the app running.

No `temperature` or `max_tokens`: reasoning models reject an explicit
temperature on both providers, and an endpoint or deployment name does not
reveal which kind you have, so both stay at the model's defaults.

deepagents has no native `"databricks:"` provider string
([#2262](https://github.com/langchain-ai/deepagents/issues/2262)), so both
branches return an instance rather than a string.

### `skills.py`

A skill is a folder with a `SKILL.md`. `SkillsMiddleware` lists its name and
description in the system prompt and reads the body only on demand — progressive
disclosure, so a 100-line procedure costs two lines of context until it applies.
Nothing here parses frontmatter: `SkillsMiddleware` re-parses it out of the
mounted file, so `SKILL.md` is mounted verbatim and all this module needs is a
folder name and the text.

Skills resolve **per owner**, against that owner's own folder:

```
agents/<role>/skills/<name>/SKILL.md
agents/<role>/subagents/<dir>/skills/<name>/SKILL.md
```

There is no merged library and no `shared/`. Two owners wanting the same skill
keep two copies — `evidence-citations` exists twice. That is the price of an
agent directory that lifts out whole.

A subagent's *spec name* may be hyphenated (`doc-analyst`) where its *directory*
cannot be (`doc_analyst`). `config.py` records the mapping as `subagent_dirs`
**on the agent** — never on the subagent spec, because anything left on a spec
is passed straight to the agent builder, which would reject the unknown key.

### `agent.py`

The one `create_deep_agent` call in the project:

```python
build_agent(role, cfg, *, tools=(), subagent_tools=None, model=None, header="")
```

Everything that differs between agents arrives as data — prompts, globs, skills
and the optional per-provider model name, all from the merged config; **tools
from the caller, already built.** A resource is never a parameter here, never
an opaque "deps" bag, never anything: this function receives a list of tools and
does not look inside it.
`header` is the same idea for prose — run-specific context the caller computes
and this function only concatenates. There is no registry, no `AgentSpec`, no
per-agent `build()` and no `middleware` key.

### `graph.py`

Both halves of the run, in one file with a banner between them. Read it top to
bottom and you get the mechanism first, then the shape it is used to build.

**Above the banner — framework.** `FlowState`, the reducers, `deep_node`, the
gates, and streaming. `FlowState` is what crosses a stage boundary and nothing
more — the resource a run reads is deliberately absent, being megabytes that
would land in every checkpoint. `folder` is enough for the app to rebuild it,
with no model and no network. `file_merge` matches deepagents' delta semantics,
including a `None` value deleting the key — a plain dict channel would let each
stage clobber the last. Nothing up here knows which nodes exist.

**Below the banner — app.** `STAGES`, `GATES`, `ingest`, `build_flow`,
`run_flow`, and the app's imports, which live down here for the same reason
everything else does. **The corpus stops at this line.** Below it, the corpus
becomes two tool lists and a prompt header; above it, nothing knows what it was.

`build_flow` is app code because the framework's job is saying *how* a deep
agent becomes a node and how the scratchpad hands off; *which* nodes, in what
order, is the application. The shape is spelled out by hand rather than read off
the config, so a branch or a fan-out is an edge you add rather than config
syntax you have to invent.

The two halves were separate modules (`nodes.py` and `flow.py`) and are now one
file, because the pair was almost always read and edited together: adding a
stage touches the bottom, and understanding what a stage *is* means reading the
top. The banner and `test_boundary.py` keep the boundary as real as a file
break did — the test checks the top half for domain words exactly as it checks
the other five modules, and fails if the banner is ever removed.

### `renderer.py`

Fed `(namespace, mode, payload)` by `stream(..., subgraphs=True)`. The plan
comes from `todos`, scratchpad lines from `files`, and indent depth from the
namespace — so an indented line is literally work happening inside a subagent's
isolated context. `app.py` subclasses it to paint Streamlit slots.

---

## 3. How a stage hands off

**The scratchpad is the handoff. Never the message list.**

Each stage is invoked with a *fresh* conversation plus the files its `reads`
globs select, and only the files its `writes` globs claim cross to the next
stage — what deepagents already does for its own subagents, one level up.

```
comparer  reads: []
          writes: /survey.md /questions.md /notes/* /handoff.md
writer    reads:  /survey.md /questions.md /notes/* /handoff.md
          writes: /COMPARISON.md          report: /COMPARISON.md
```

A file the agent writes but `writes` does not claim — `/scratch.md` in the tests
— never leaves the stage. `report:` names the file the flow lifts into parent
state when the stage finishes. Stage boundaries are checkpointed, so when the
write stage fails, resuming the same `thread_id` picks up after `comparer`
without re-reading a single PDF.

**On a revise** the stage is re-invoked with its own previous `writes` seeded
back in, plus `review.revision_prompt` with the human's comments substituted.
The seeding is not optional: `comparer` has `reads: []`, so without it the stage
would be asked to revise a draft it cannot see.

---

## 4. The traps

These are the ones that cost real debugging time. Each has a test.

**A subagent that is given `tools` stops inheriting.** Omitting the key makes a
subagent inherit its parent's tools — including the scratchpad tools it needs to
write notes at all. `tools: []` does not add nothing; it *strips* them. So
`build_agent` checks the list for emptiness before setting the key, and
`doc_analyst/tools.py` returns `[]` precisely to keep the key absent.

**A skill only exists if it is mounted.** `create_deep_agent(skills=[...])` takes
*source paths*, not content, and `SkillsMiddleware` re-parses each `SKILL.md`
out of the state backend. So the files must be in the agent's `files` at invoke
time — `skill_files(cfg, role)` does that, and `deep_node` calls it at the seam.
Mount a body with its frontmatter stripped and every skill is silently skipped
as "no valid YAML frontmatter found". And pass `skills=None`, not `skills=[]`,
for an agent with none: an empty source list still prints a Skills System block
telling the model to go create some.

**Nothing expensive may share a node with `interrupt()`.** LangGraph re-executes
a node from the top when you resume it. A gate living at the end of `deep_node`
would re-run the entire deep agent every time somebody pressed Approve. That is
the whole reason each gate is its own tiny node: here, running twice costs a
dict comprehension.

**The checkpointer belongs to the parent.** Each agent inherits it as a
subgraph. Passing one to `create_deep_agent` as well opens a second namespace.

**A tool cannot read the scratchpad.** That belongs to deepagents' filesystem
middleware; a tool sees only its own arguments. So it takes what it needs as
parameters, or closes over a resource — which is what `make_tools` is for.

**`write_todos` is opt-in.** A bare `create_deep_agent()` gives you the
filesystem tools and `task` but not `write_todos` — it comes from
`TodoListMiddleware`. Without it the PLAN panel stays blank forever.

---

## 5. Adding things

**A tool** — a `@tool` function inside `make_tools` in that agent's `tools.py`,
and a line in its `prompt.md`. A tool the prompt never mentions rarely gets
called.

Every `tools.py`, agent and subagent alike, exports one factory,
`make_tools(corpus) -> list` — a factory because a static list can never hold a
tool that closes over the corpus, and all of them do. **Each agent wraps the
`Corpus` methods itself**, `_guard` included. That duplication is the point: the
docstring is the instruction the model reads. The comparer's `read_document`
says *read only the opening pages*; the writer's says *go to the page the notes
cite and check it yourself*. The writer has no `list_documents` at all — its
corpus is already in the prompt header, and not having the tool is one fewer way
for it to re-survey instead of writing.

**A skill** — a folder in the owner's `skills/` plus its name in that owner's
`agent.yaml` or `subagent.yaml`. No code.

**A model for one stage** — a `model:` map in that agent's `agent.yaml`, one
line per provider. No block means the environment's default. No code.

**A subagent** — a directory under the parent's `subagents/`, its name in the
parent's `subagents:` list, and an entry in `build_flow`'s `subagent_tools` if
it needs private tools. It appears on the parent's `task` tool automatically.

**A stage** — a directory under `agents/`, plus a node and an edge in
`build_flow`. That is all: no registry entry and no new Python. `deep_node` is
generic, so the new stage gets the same fresh conversation, reads/writes
contract, skill mounting and checkpointing as the other two. A test builds
exactly this three-stage graph and runs it end to end. Giving it a gate is three
more lines, the same three every time — a node, an edge in, a conditional edge
out — and `gate_node` reads the globs off the config, so none of them names a
file.

---

## 6. Testing

`pytest -q` — no model, no workspace, no network. Every test drives the **real**
graph, the real deep agents, the real middleware and the real reducers; the only
thing faked is the model's replies, and at the gates, the human.

```
tests/helpers.py       Scripted / Capturing / Binding models, corpora
tests/test_config.py   the merged shape, validation, tracing, the Azure rules
tests/test_corpus.py   extraction, page-accurate citations, truncation
tests/test_skills.py   per-owner lookup, the mount, config-time validation
tests/test_agents.py   what each agent is built with, its skills, its tools
tests/test_flow.py     the stage contract, resuming, and the review gates
tests/test_boundary.py the framework five, and graph.py's top half, carry
                       no domain words
```

The corpus tests read the PDFs in `sample_docs/` and skip if it is empty.
