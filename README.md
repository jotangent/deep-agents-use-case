# Document Comparer

A small deep agent that reads a folder of related PDFs — policy frameworks,
standards, guidance, papers — and writes a comparison report: where they agree,
where they genuinely diverge, and what none of them address.

**It is also a pattern, not a product.** Five of the eight modules contain no
domain word at all — no corpus, no PDF, no document, no page — and so does the
top half of the sixth, `graph.py`. You copy those into a new project and write
your own resource class, your own bottom half of `graph.py` and your own
`agents/` tree. See [Use this for your own domain](#use-this-for-your-own-domain).

**An agent is a directory.** Everything the `comparer` is — its prompts, its
reads/writes globs, its skills, its tools, its subagent — lives in
`src/doc_comparer/agents/comparer/`, and the `writer` has the identical file set
beside it. The one module that names a stage is `graph.py`, which wires the
graph by hand, so the shape of the run is readable in one place.

```
.env                       provider, credentials, default model, LangSmith  DEPLOYMENT
app.py                     Streamlit front end — the only one              START HERE
draw.py                    draw the flow from the config — .mmd, .png, .svg
src/doc_comparer/
  __init__.py              a docstring. Nothing is re-exported
  config.yaml              docs, run, review, question — what it DOES   TUNE FREELY
  ── the framework — copy these five, they name no domain ─────────────────
  config.py                paths, config.yaml + every agent dir → one dict, tracing
  model.py                 databricks | azure_openai → a chat model
  skills.py                read a SKILL.md, mount it per owner into a scratchpad
  agent.py                 the one create_deep_agent call
  renderer.py              the live view of stages, plans, tools and delegations
  ── both halves, one file, a banner between them ─────────────────────────
  graph.py                 above: FlowState, the reducers, the nodes, the gates,
                           streaming — framework, no domain word
                           below: the corpus tools, the prompt header, the wiring
  ── the app — the worked example ─────────────────────────────────────────
  corpus.py                PDFs as pages in memory. No langchain, no @tool
  agents/<name>/           ONE DIRECTORY PER AGENT                        TUNE FREELY
    __init__.py            a docstring — the directory is a package, no code
    agent.yaml             reads/writes globs, skills, subagents, task, model
    prompt.md              the system prompt
    tools.py               make_tools(corpus) — private to this agent
    skills/                SKILL.md procedures only this agent uses
    subagents/<name>/      subagent.yaml, prompt.md, tools.py, skills/
tests/                     102 tests, no model or workspace
ARCHITECTURE.md            the split, the modules, the seam, and the traps
```

### Layout

Three layers, and the directories say which is which:

| Layer | Where | What it is |
|---|---|---|
| Agent harness | `deepagents`, in the lockfile | The agent loop, the scratchpad, tool dispatch, subagent delegation, `SkillsMiddleware`. Not ours. |
| One agent | `agents/<name>/` | Everything that agent is: prompts, globs, skills, tools, subagents. |
| Everything else | the eight modules above | Five that assemble an agent and run the stages, two that say what this particular app is, and `graph.py`, which is one of each with a banner between. |

## The flow

Deep agents run as nodes of a parent `StateGraph`, checkpointed in memory. The
graph is written out in `build_flow()` in `graph.py`; each stage's behaviour
comes from its own directory under `agents/`:

```
START ─▶ ingest ─▶ comparer ─▶ review_compare ─▶ writer ─▶ review_report ─▶ END
                      ▲             │              ▲            │
                      └── revise ───┘              └── revise ──┘

ingest           records folder, doc names and page counts — never the text
comparer         surveys, frames the questions, delegates one doc-analyst per
                 document, leaves /handoff.md
                 skills: document-triage, handoff-notes
review_compare   human gate — approve, edit, or send it back
writer           settles the disputes /handoff.md names against the sources,
                 writes /COMPARISON.md
                 skills: comparison-report, evidence-citations
review_report    human gate — the report is only written to disk past this one
```

The two `review_*` nodes are the human gates. Each one pauses the run and shows
you what the stage just wrote; you approve it, edit the files and approve, or
send it back with comments and the same stage runs again. They are `enabled`
under `review:` in `src/doc_comparer/config.yaml` — the config lives inside the
package, not at the repo root — and only the Streamlit app honours them — see
[Reviewing as it goes](#reviewing-as-it-goes).

`python draw.py --png` draws the same thing as a picture (`flow.png`, at the
repo root); with no flag it writes the Mermaid source (`flow.mmd`), which
renders in a ` ```mermaid ` fence on GitHub, on mermaid.live, or in a VS Code
preview. `ARCHITECTURE.md` embeds it. Either way it is generated from `STAGES`
and the config, so it cannot drift from them — the `--png`/`--svg` path shells
out to mermaid-cli and needs Node (`mmdc` if installed, otherwise `npx`); the
`.mmd` path needs nothing.

The scratchpad (`files`) is the handoff, never the message list: each stage is
invoked with a fresh conversation plus the files its `reads` globs select, and
only the files its `writes` globs claim cross to the next stage. That is what
deepagents already does for its own subagents, one level up.

The corpus itself stays out of state — it is megabytes of PDF text and would
land in every checkpoint. Only `folder` is kept, which is enough to rebuild it
deterministically. So when the write stage fails, resuming the same `thread_id`
picks up after `compare` without re-reading a single PDF.

## Setup

```bash
cp .env.example .env        # set MODEL_PROVIDER and that provider's credentials
pip install -e .            # or: uv pip install -e .
streamlit run app.py
```

**Where each kind of setting lives.** The repo root now holds only what a
*deployer* changes; the package holds what the app *is*:

| File | What it holds |
|---|---|
| `.env` | Which provider, its credentials, its default model, and LangSmith. |
| `src/doc_comparer/agents/<name>/agent.yaml` | An optional per-agent model name, per provider. |
| `src/doc_comparer/config.yaml` | `docs`, `run`, `review`, `question`. Nothing else. |

So switching from Databricks to Azure OpenAI is one line of `.env`
(`MODEL_PROVIDER=`) plus that provider's credentials, and no YAML at all.

The editable install is not optional: the package lives under `src/`, so
`app.py` and `pytest` only find `doc_comparer` once it is installed. It also
pulls in the dependencies; `requirements.txt` still pins the exact versions if
you would rather install those first.

Upload two or more related PDFs, review the corpus listing, and press **Compare
documents** — it sits right under the upload, at the top of the page.

Below it is **one panel per stage**, comparer then writer, both there from the
start. Each holds that stage's plan (refreshed in place as it checks items off),
a scrolling activity log of its tool calls and delegations, the files it wrote,
and its three review buttons. Neither panel grows the page, and the buttons are
greyed out until that stage is the one waiting on you — so the shape of the run
is on screen before anything happens, and you can still read what the comparer
produced while the writer is working. After the last approval the finished
COMPARISON.md appears underneath, rendered inline with a download button.

`.env` is read automatically at startup (`load_config` calls `load_dotenv`), so
nothing needs exporting. Anything already exported in your shell wins over the
value in `.env`.

No YAML file reads the environment: there is no `${VAR}` substitution anywhere,
and no credential, provider name or endpoint appears in `config.yaml`.
`model.py` and the LangChain SDKs read the environment themselves. For Azure
OpenAI, `.env` is the whole of it:

```bash
# .env
MODEL_PROVIDER=azure_openai
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=<your deployment name, not the model name>
```

A bad `MODEL_PROVIDER` fails at `load_config()`, before a single agent is built.

In the app, documents arrive one of two ways: **Upload** (works anywhere,
including a hosted deployment, where there is no user filesystem to point at)
or **Server folder** (a path on the machine running the app, handy locally).

Scanned or image-only PDFs extract as empty pages; `list_documents` reports that
count, so you can see it in the opening listing before the run gets far.

## Reviewing as it goes

The flow stops after the comparer and again after the writer. The stage that is
waiting on you is the one whose panel lights up — `○ waiting`, `◐ running`,
`◆ waiting for your review`, `● approved` — and its three buttons become live:

| | What happens |
|---|---|
| **Approve** | The next stage runs on what the agent wrote. |
| **Approve with edits** | Your text replaces the agent's in the scratchpad first. |
| **Request revision** | The *same* stage runs again, seeing its own previous output plus your comments. |

Editable files are the ones the **next** stage will actually read — the writer's
`reads` globs at the first gate, the writer's own `writes` at the last. Anything
else is shown for context but not for editing, because changing a file nobody
downstream opens would be a change with no effect. That set is derived from the
config, so granting the writer a new input makes it editable at the gate with no
code change.

A revision is not a fresh start. The stage is re-invoked with its own previous
output seeded into the scratchpad — which matters most for the comparer, whose
`reads` is empty, so without it the stage would be asked to fix a draft it could
not see — and `review.revision_prompt` is prepended to its task prompt with your
comments substituted in. Edit that prompt in `config.yaml` like any other
behaviour.

Under the hood each gate is its own tiny node calling LangGraph's `interrupt()`.
It is separate from the stage on purpose: LangGraph re-executes a node from the
top when you resume it, so a gate living at the end of `deep_node` would re-run
the whole deep agent every time you pressed Approve.

To turn the gates off entirely — for a scripted or unattended run — set
`review.enabled: false`. The graph keeps both nodes; they simply return nothing
and route straight on, which is the linear flow half the tests
use.

## Skills

Long procedures — how to cite a page, how to triage a 200-page PDF, what a
handoff must contain, how the report is structured — live in a `skills/` folder,
one folder per skill with a `SKILL.md`. **A skill lives with the owner that uses
it** — there is no shared pool and no merged library:

```
src/doc_comparer/agents/comparer/skills/document-triage/SKILL.md
src/doc_comparer/agents/comparer/skills/handoff-notes/SKILL.md
src/doc_comparer/agents/comparer/subagents/doc_analyst/skills/document-triage/SKILL.md
src/doc_comparer/agents/comparer/subagents/doc_analyst/skills/evidence-citations/SKILL.md
src/doc_comparer/agents/writer/skills/comparison-report/SKILL.md
src/doc_comparer/agents/writer/skills/evidence-citations/SKILL.md
```

Two owners wanting the same skill keep two copies, as `evidence-citations` and
`document-triage` do. That is the price of an agent directory that lifts out
whole, and it is cheaper than a lookup table plus a duplicate-name error.

Each skill's **name and description** go into the system prompt of the agents
granted it; the body is read on demand with `read_file`. That is progressive
disclosure: a 100-line procedure costs two lines of context until the agent
decides it applies.

Grants are per agent and per subagent, and they overlap without being identical:

| | comparer | doc-analyst | writer |
|---|---|---|---|
| `document-triage` | ● | ● | |
| `evidence-citations` | | ● | ● |
| `handoff-notes` | ● | | |
| `comparison-report` | | | ● |

Each is mounted into the scratchpad under its owner's namespace
(`/skills/<owner>/<skill>/SKILL.md`), so a subagent that inherits the parent's
state still does not inherit the parent's grant. The mount is an input to a
stage: it never crosses a stage boundary and never reaches a checkpoint.

**To add one:** write `<owner>/skills/<name>/SKILL.md` with `name` and
`description` in the frontmatter, then add `<name>` to that owner's `agent.yaml`
or `subagent.yaml`. A name with no folder behind it is rejected when the config
loads — naming the path it looked in — not minutes into a paid run.

## Adding a stage

Two steps, and no new agent-building code at either. First, a directory:

```
src/doc_comparer/agents/reviewer/
  __init__.py       a one-line docstring — so tools.py is importable
  agent.yaml        reads: ["/COMPARISON.md", "/handoff.md"]
                    writes: ["/REVIEW.md"]
                    report: /REVIEW.md
                    skills: [evidence-citations]
                    subagents: []
                    task: |
                      Review /COMPARISON.md and write /REVIEW.md.
  prompt.md         You check the report's citations against the sources.
  tools.py          make_tools(corpus) -> []     <- empty, not absent
  skills/           evidence-citations/SKILL.md
```

`tools.py` is a factory, not a `TOOLS` list, because a static list can never
hold a tool that closes over the corpus. Each agent wraps the `Corpus` methods
itself, with its own docstrings and its own `_guard` — that duplication is
deliberate, since the docstring is the instruction the model reads and tuning it
per agent is the whole reason these are not shared. Returning `[]` is not the
same as passing `tools=[]`: a subagent that omits the key inherits its parent's
tools, including the scratchpad it writes notes to, so an empty list stays out
of the spec.

Second, wire it into the graph, in the app half of `doc_comparer/graph.py` —
below the app banner, where the corpus is already in scope — its tools, a node,
an edge, and the name in `STAGES` so the breadcrumb, the banner and the diagram
list it:

```python
STAGES = ["comparer", "writer", "reviewer"]

# ...in build_flow():
    tools["reviewer"] = reviewer_tools.make_tools(corpus)
    subagent_tools["reviewer"] = {}
    g.add_node("reviewer", stage("reviewer"))
    g.add_edge("review_report", "reviewer")   # was: review_report -> END
    g.add_edge("reviewer", END)
```

There is no third step. No registry entry, no `AgentSpec`, no `build()` of its
own: one `build_agent` assembles every agent from its directory, and `deep_node`
is generic, so the new stage gets the same fresh conversation, reads/writes
contract, skill mounting and checkpointing as the other two. There is a test
that builds exactly this three-stage graph and runs it end to end.

Giving it a review gate of its own is three more lines, and the same three every
time — a node, an edge in, and the conditional edge out:

```python
GATES = {"comparer": "review_compare", "writer": "review_report",
         "reviewer": "review_review"}

# ...in build_flow():
    g.add_node("review_review", gate_node("reviewer", cfg))
    g.add_edge("reviewer", "review_review")
    g.add_conditional_edges("review_review", gate_route("reviewer", END),
                            {"reviewer": "reviewer", END: END})
```

`gate_node` reads the role's `writes` for what to show and the next role's
`reads` for what may be edited, so neither line names a file.

Writing the graph out by hand rather than looping over a config list is
deliberate. A stage that has to fan out, loop, or branch on what the last one
produced is an edge you add here, not a shape you have to invent config syntax
for.

## Use this for your own domain

The point of the split. The five framework modules — `config.py`, `model.py`,
`skills.py`, `agent.py`, `renderer.py` — contain no domain word at all, and
neither does `graph.py` above its app banner. `tests/test_boundary.py` fails if
one creeps into either, and it checks the banner is still there. Copy them, plus
`config.yaml`, `app.py` and `draw.py`, and write three things:

1. **Your resource class**, in place of `corpus.py`. A plain reader with no
   langchain import and no `@tool` — a database handle, a ticket API, a repo on
   disk. Keep it pure so it stays testable with no model and no network, and
   keep out of `FlowState` anything too big to sit in every checkpoint.

2. **Your half of `graph.py`** — everything below the app banner, and its
   imports with it. This is where your resource becomes tool lists and a prompt
   header, and it is the last place that knows what it is. Declare `STAGES` and
   `GATES`, then write the graph out by hand — a node and an edge per stage.
   `deep_node` and `gate_node`, above the banner, do the rest and stay as they
   are.

3. **Your `agents/<name>/` tree.** One directory per agent: `agent.yaml` for the
   reads/writes contract, `prompt.md`, `tools.py` exporting `make_tools`,
   `skills/`, and `subagents/` if it delegates.

You touch none of the five, nor anything above the banner. There is no registry
to register with, no base class to subclass, and no `builder` hook —
`build_agent` takes a role, the merged config, and a list of tools you built.

## Your three requirements

### 1. LangSmith

Off by default. Turning it on is a config change, not a code change — nothing
in `doc_comparer` imports langsmith or passes callbacks; LangChain and LangGraph
auto-instrument from environment variables.

```bash
pip install langsmith
# in .env — all three, nothing in the YAML:
LANGSMITH_ENABLED=true
LANGSMITH_API_KEY=ls__...
LANGSMITH_PROJECT=doc-comparer
```

Subagent runs nest automatically under the parent trace. Enabled without a key
→ the run continues untraced and says so in the banner rather than dying.

> Trace payloads carry tool outputs — here, document text. Fine for public
> policy PDFs; check before pointing this at private documents.

### 2. YAML-defined agents and subagents

Each agent is a directory under `src/doc_comparer/agents/`, and its `agent.yaml`
holds the contract: `reads`/`writes` globs, `skills:`, the `task:` prompt, an
optional per-provider `model:` name, and the directory names of its subagents. Its
`prompt.md` holds the system prompt. Every subagent gets the same treatment one
level down:
`subagents/<dir>/subagent.yaml` (`name`, `description`, `skills`) plus its own
`prompt.md`. The global `config.yaml` holds the `question` the run starts from
and every limit.

`doc_comparer/config.py` only reads all of that, and merges it into one dict of
exactly the shape the single YAML used to produce — `cfg["agents"]["comparer"]
["system_prompt"]` and the rest are unchanged, so the graph, the diagram and the
app never learned it had been split. To change how a stage behaves —
phases, report shape, how aggressively it delegates — edit that agent's
`prompt.md`.

**Subagents belong to one agent.** They live in that agent's `subagents/`
folder, not in a shared pool other agents can draw from, so listing one
directory tells you everything a stage can delegate to. Adding one is a new
folder plus its name in the parent's `subagents:` list; it shows up on that
agent's `task` tool automatically. Two agents that want the same helper each
declare their own. The directory name is importable (`doc_analyst`) and
`subagent.yaml`'s `name:` is what the model calls (`doc-analyst`) — the latter
is authoritative.

**A per-agent model is optional, and named per provider.** An `agent.yaml` may
carry:

```yaml
model:
  databricks: databricks-claude-haiku-4-5
  azure_openai: gpt-5
```

A name per provider, not a bare string: `databricks-claude-sonnet-4-5` means
nothing to Azure, and the point of `MODEL_PROVIDER` is that flipping it alone
keeps the app running. Omit the block, or omit one provider's line, and that
agent falls back to `DATABRICKS_ENDPOINT` / `AZURE_OPENAI_DEPLOYMENT` from
`.env`. Both shipped agents name their own on both sides, so which model a stage
runs on is readable in its own `agent.yaml` rather than inferred from the
environment. A key that is not a provider name — `azure:` — is rejected at load,
naming the agent, rather than silently falling back.

If an agent *does* rely on the fallback, the variable behind it has to be set:
`load_config()` raises when `DATABRICKS_ENDPOINT` / `AZURE_OPENAI_DEPLOYMENT` is
missing **and** some agent needs it, naming both. A tree where every agent names
its own — the shipped one — loads fine with the variable unset.

**Every name has to exist on the provider it names.** Nothing validates that at
load time — it cannot, without calling the provider — so a deployment or
endpoint that was never created fails at the first call of *that stage*, after
the earlier ones have already run and been paid for. Check yours first:
`databricks serving-endpoints list`, or in Azure AI Foundry under Deployments.

### 3. Databricks or Azure OpenAI

One line of `.env`:

```bash
MODEL_PROVIDER=databricks        # or: azure_openai
```

Both branches are already configured, and everything either one needs is in the
same file:

| Provider | Credentials (`.env`) | Default model (`.env`) |
|---|---|---|
| `databricks` | `DATABRICKS_HOST`, `DATABRICKS_TOKEN` | `DATABRICKS_ENDPOINT` |
| `azure_openai` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | `AZURE_OPENAI_DEPLOYMENT` |

`AZURE_OPENAI_MODEL` is the one optional extra: Azure only ever tells the client
the deployment name, which is arbitrary, so set it for a deployment named
something opaque like `prod-v2`. A self-describing name (`gpt-5`, `o4-mini`) is
recognised on its own and needs nothing.

Inside a Databricks notebook auth is ambient — no env vars needed.

Note: deepagents has no native `"databricks:"` provider string
([#2262](https://github.com/langchain-ai/deepagents/issues/2262)), so both
branches build a model instance and pass the object. `create_deep_agent`'s
`model` accepts `str | BaseChatModel | None`.

## Watching it think

```
┌ PLAN ───────────────────────────────────────────────────────
│ ● Survey documents
│ ◐ Frame comparison questions
│ ○ Write comparison
└─────────────────────────────────────────────────────────────

  ◆ list_documents()
  ▤ scratchpad created /survey.md

  ⇗ DELEGATE → doc-analyst
  │ Read Beta-AI-Regulation-2024. Answer Q1-Q5. Write /notes/Beta.md
  │   ◆ search_documents(query=risk tier, name=Beta-AI-Regulation-2024)
  │   ▤ scratchpad created /notes/Beta.md
  ⇙ returned from doc-analyst (388 chars)
```

`○ ◐ ●` is pending / in progress / done. `◆` is a document read, `▤` the
scratchpad, `⇗ ⇙` delegation. Indented `│` lines are work happening *inside* a
subagent's isolated context — the clearest way to see why delegation keeps the
main context small. Toggle with `run.show_thinking`.

## How it works

Four phases, defined in each agent's `prompt.md` and the skills it points at:

1. **Survey** — read the opening pages of each document, write `/survey.md`.
2. **Frame** — derive 4–6 comparison questions from what was actually found,
   not a generic template. Written to `/questions.md`.
3. **Delegate** — one `doc-analyst` per document, in parallel. Each gets the
   questions in its task description and writes `/notes/<doc>.md`. Subagents
   can't see the main conversation, so the scratchpad is their only channel.
4. **Synthesize** — read all the notes, write `/COMPARISON.md`.

### Evidence rules

The full rules are in `evidence-citations/SKILL.md`, which the writer and each
analyst each carry a copy of. In short: every claim cites document and page
(`NIST-AI-RMF p.14`), never cite a page you have not opened, and unverifiable
claims are prefixed `UNVERIFIED:`. The rule that matters most:

> **Silence is not disagreement.** A document that doesn't address a topic is
> not taking the opposite position. Conflating the two is the main way a
> comparison like this produces confident nonsense, so "does not address" is an
> explicitly valid answer for the analysts.

## Testing

```bash
pytest -q
```

```
tests/helpers.py       Scripted / Capturing / Binding models, corpora
tests/test_config.py   the merged shape, validation, the Azure rules
tests/test_corpus.py   extraction, page-accurate citations, truncation
tests/test_skills.py   per-owner lookup, the mount, config-time validation
tests/test_agents.py   what each agent is built with, its skills, its tools
tests/test_flow.py     the stage contract, resuming, and the review gates
tests/test_boundary.py the framework five, and graph.py's top half, carry
                       no domain words
```

The corpus tests read the PDFs in `sample_docs/` and skip if it is empty.
Everything else needs no model, workspace or network.

**Verified** — 93 tests: config validation, both provider branches configured,
PDF extraction with page-accurate citations, truncation messages, name
resolution, tools returning errors as text rather than raising, the reads/writes
stage contract, **resuming a failed write stage without re-running compare**,
**a third stage added as a directory, a node and an edge**, per-owner skill
scoping — including capturing the real system prompt to prove a subagent's
skills are not the parent's — that each agent gets its own private tools and not
the other's, that `doc-analyst` **inherits** `document_outline` and `write_file`
rather than being handed them, `verify_quote` and `document_outline` themselves,
and **end-to-end runs of the real graph** with a scripted model: real deepagents
middleware, real LangGraph, real tools, including a bad document name surfacing
as an error line instead of killing the run.

The review gates are the second half of `test_flow.py`: that the flow actually
pauses, that the payload offers exactly the files the next stage reads, and that
each of the three answers lands where it says it does — approve runs the writer,
an edit reaches the writer's scratchpad, revise re-runs the comparer with the
comments in its task prompt and its own `/questions.md` back in front of it, and
`review.enabled: false` is the linear path. The human is the only thing faked:
each answer is a `Command(resume=...)`.

**Not verified** — needs your workspace: that a Databricks or Azure endpoint
responds, that the configured endpoint/deployment exists, that a real model
frames good questions or writes a good comparison, and how long a run takes on
full-size documents. Several-hundred-page PDFs are the ones to watch if runs
get slow.

## Version notes

Pinned against deepagents 0.7.8 / langchain 1.3.17 / langgraph 1.2.11.

- **`write_todos` is opt-in.** A bare `create_deep_agent()` gives you the
  filesystem tools and `task`, but *not* `write_todos` — it comes from
  `TodoListMiddleware`, imported from `langchain.agents.middleware`, not from
  `deepagents`. A test guards against it being removed.
- **Subagents need `system_prompt`**, not `prompt`, in 0.7.x.
- **Subagents get no `tools` key on purpose** — omitting it makes them inherit
  the parent's tools, including the scratchpad they need to write notes to. So
  `build_agent` checks the subagent's tool list for emptiness before setting the
  key, rather than passing `tools=[]` through.
- **`recursion_limit` defaults to 25**, far too low here. Set to 200 in
  `src/doc_comparer/config.yaml`.
- **Skills are read back out of the backend.** `create_deep_agent(skills=[...])`
  takes *source paths*, not content, and `SkillsMiddleware` re-parses each
  `SKILL.md`'s frontmatter from the backend to build the prompt list. With the
  default state backend that means the files must be in the agent's `files` at
  invoke time (`skill_files()` does this), and must be mounted with their
  frontmatter intact — a stripped body is silently skipped. A test guards it.
- **`skills=None`, not `skills=[]`**, for an agent with no skills: an empty
  source list still prints a Skills System block telling the model to go create
  some.
