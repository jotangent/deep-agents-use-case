# Document Comparer

A small deep agent that reads a folder of related PDFs — policy frameworks,
standards, guidance, papers — and writes a comparison report: where they agree,
where they genuinely diverge, and what none of them address.

**Behaviour is data; mechanism is code.** `agent_config.yaml` and `skills/` say
what the agents do; the `doc_comparer` package says how any agents run. No
module in the package names a stage, a skill or a prompt — the one exception is
`config.py`, which knows the role name it lifts a pre-graph config into.

```
agent_config.yaml   flow, per-stage prompts, subagents, skills, limits  TUNE FREELY
skills/             SKILL.md procedures, granted per agent               TUNE FREELY
app.py              Streamlit front end                                  START HERE
main.py             the same run as a terminal script
mermaid.py          draw the flow from the config — .mmd, .png or .svg
doc_comparer/
  config.py         load the YAML, substitute ${VAR}, validate every reference
  corpus.py         a folder of PDFs as pages in memory, and as agent tools
  skills.py         the SKILL.md library, mounted per agent
  renderer.py       the live view of stages, plans, tools and delegations
  agent.py          model, tracing, build one agent by role, stream a graph
  flow.py           the parent graph: ingest, then `flow:` in order
tests/              68 tests, no model or workspace
ARCHITECTURE.md     every file, in detail
```

## The flow

Deep agents run as nodes of a parent `StateGraph`, checkpointed in memory. The
stages come from `flow:` in the YAML — `flow.py` names none of them:

```
ingest ──▶ comparer ──▶ writer
   │          │            │
   │          │            └─ settles the disputes /handoff.md names against
   │          │               the sources, writes /COMPARISON.md
   │          │               skills: comparison-report, evidence-citations
   │          └─ surveys, frames the questions, delegates one doc-analyst
   │             per document, leaves /handoff.md
   │             skills: document-triage, handoff-notes
   └─ records folder, doc names and page counts — never the extracted text
```

`python mermaid.py --png` draws the same thing as a picture (`flow.png`);
plain `python mermaid.py` writes the Mermaid source (`flow.mmd`), which renders
in a ` ```mermaid ` fence on GitHub, on mermaid.live, or in a VS Code preview.
`ARCHITECTURE.md` embeds it. Either way it is generated from the config, so it
cannot drift from it — the `--png`/`--svg` path shells out to mermaid-cli and
needs Node (`mmdc` if installed, otherwise `npx`); the `.mmd` path needs nothing.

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
pip install -r requirements.txt
cp .env.example .env        # then fill in your provider credentials
streamlit run app.py
```

Upload two or more related PDFs, review the corpus listing, and press **Compare
documents**. While it runs you get two fixed panels — the plan, refreshed in
place as the agent checks items off, and a scrolling activity log of tool calls
and delegations. Neither grows the page. When the run ends the live view is
replaced by the finished COMPARISON.md, rendered inline with a download button;
the plan and full log stay available in expanders underneath.

The terminal version is still there and behaves identically — `python main.py`
asks for a folder and writes `COMPARISON.md` next to itself. Both drive the
same `doc_comparer` package and the same `agent_config.yaml`.

`.env` is read automatically at startup (`load_config` calls `load_dotenv`), so
nothing needs exporting. Anything already exported in your shell wins over the
value in `.env`.

For Azure OpenAI you need all four:

```bash
MODEL_PROVIDER=azure_openai
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=<your deployment name, not the model name>
```

In the app, documents arrive one of two ways: **Upload** (works anywhere,
including a hosted deployment, where there is no user filesystem to point at)
or **Server folder** (a path on the machine running the app, handy locally).

Scanned or image-only PDFs extract as empty pages; `list_documents` reports that
count, so you can see it in the opening listing before the run gets far.

## Skills

Long procedures — how to cite a page, how to triage a 200-page PDF, what a
handoff must contain, how the report is structured — live in `skills/`, one
folder per skill with a `SKILL.md`:

```
skills/evidence-citations/SKILL.md
skills/document-triage/SKILL.md
skills/handoff-notes/SKILL.md
skills/comparison-report/SKILL.md
```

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

**To add one:** write `skills/<name>/SKILL.md` with `name` (matching the folder)
and `description` in the frontmatter, then add `<name>` to an agent's or
subagent's `skills:` list. A name that is not in the library is rejected when the
config loads, not minutes into a paid run.

## Adding a stage

Define the agent, name it in `flow:`, done:

```yaml
flow: [comparer, writer, reviewer]

agents:
  reviewer:
    reads:  ["/COMPARISON.md", "/handoff.md"]
    writes: ["/REVIEW.md"]
    report: /REVIEW.md
    skills: [evidence-citations]
    system_prompt: |
      You check the report's citations against the sources.
    task_prompt: |
      Review /COMPARISON.md and write /REVIEW.md.
```

No Python changes: the graph, the live view's breadcrumb, the terminal banner
and the Mermaid diagram all read the stage list off the config. There is a test
that does exactly this and runs the three-stage flow end to end.

## Your three requirements

### 1. LangSmith

Off by default. Turning it on is a config change, not a code change — nothing
in `doc_comparer` imports langsmith or passes callbacks; LangChain and LangGraph
auto-instrument from environment variables.

```bash
pip install langsmith
# in .env (or exported):
LANGSMITH_API_KEY=ls__...
LANGSMITH_ENABLED=true
```

Subagent runs nest automatically under the parent trace. Enabled without a key
→ the run continues untraced and says so in the banner rather than dying.

> Trace payloads carry tool outputs — here, document text. Fine for public
> policy PDFs; check before pointing this at private documents.

### 2. YAML-defined agents and subagents

`agent_config.yaml` holds a `flow:` list and an `agents:` map keyed by role —
`comparer` and `writer` — each with its own `system_prompt`, `task_prompt`,
`reads`/`writes` globs, `skills:`, an optional `model:` override, and the
subagents it draws from the shared `subagents:` pool (`name`, `description`,
`system_prompt`, `skills`). Plus the `question` the run starts from and every
limit. `doc_comparer/config.py` only reads it. To change how a stage behaves —
phases, report shape, how aggressively it delegates — edit the YAML.

Adding a subagent is appending to the pool and naming it in an agent's
`subagents:` list. It shows up on that agent's `task` tool automatically.

A per-agent `model:` override merges over the top-level `model:` block, so a
stage names only the keys it wants to change.

Configs in the old single-agent shape (one top-level `system_prompt`, a flat
`subagents:` list) still load — `_normalize()` lifts them into a single
`comparer`.

### 3. Databricks or Azure OpenAI

One key:

```yaml
model:
  provider: databricks        # or: azure_openai
```

or `export MODEL_PROVIDER=azure_openai`. Both branches are already configured.

| Provider | Env vars | Config key |
|---|---|---|
| `databricks` | `DATABRICKS_HOST`, `DATABRICKS_TOKEN` | `model.databricks.endpoint` |
| `azure_openai` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | `model.azure_openai.deployment` |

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

Four phases, defined in the YAML prompts and the skills they point at:

1. **Survey** — read the opening pages of each document, write `/survey.md`.
2. **Frame** — derive 4–6 comparison questions from what was actually found,
   not a generic template. Written to `/questions.md`.
3. **Delegate** — one `doc-analyst` per document, in parallel. Each gets the
   questions in its task description and writes `/notes/<doc>.md`. Subagents
   can't see the main conversation, so the scratchpad is their only channel.
4. **Synthesize** — read all the notes, write `/COMPARISON.md`.

### Evidence rules

The full rules are in `skills/evidence-citations/SKILL.md`, read by the writer
and by each analyst. In short: every claim cites document and page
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

The corpus tests read PDFs from a `docs/` folder next to `main.py` and skip if
it's empty — drop a couple of PDFs there if you want them to run. Everything
else needs no model, workspace or network.

**Verified** — 68 tests: config validation and env substitution, both provider
branches configured, PDF extraction with page-accurate citations, truncation
messages, name resolution, tools returning errors as text rather than raising,
the reads/writes stage contract, **resuming a failed write stage without
re-running compare**, **adding a third stage in config alone**, the skills
library and its per-owner scoping — including capturing the real system prompt
to prove a subagent's skills are not the parent's — and **end-to-end runs of the
real graph** with a scripted model: real deepagents middleware, real LangGraph,
real tools, including a bad document name surfacing as an error line instead of
killing the run.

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
  the parent's tools, including the scratchpad they need to write notes to.
- **`recursion_limit` defaults to 25**, far too low here. Set to 200 in the
  YAML.
- **Skills are read back out of the backend.** `create_deep_agent(skills=[...])`
  takes *source paths*, not content, and `SkillsMiddleware` re-parses each
  `SKILL.md`'s frontmatter from the backend to build the prompt list. With the
  default state backend that means the files must be in the agent's `files` at
  invoke time (`skill_files()` does this), and must be mounted with their
  frontmatter intact — a stripped body is silently skipped. A test guards it.
- **`skills=None`, not `skills=[]`**, for an agent with no skills: an empty
  source list still prints a Skills System block telling the model to go create
  some.
