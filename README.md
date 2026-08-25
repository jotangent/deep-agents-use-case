# Document Comparer

A small deep agent that reads a folder of related PDFs — policy frameworks,
standards, guidance, papers — and writes a comparison report: where they agree,
where they genuinely diverge, and what none of them address.

**Two things matter:** `agent_config.yaml` (all behaviour) and the
`doc_comparer` package (all mechanism).

```
agent_config.yaml   model, prompts, subagent, limits          TUNE FREELY
app.py              Streamlit front end                        START HERE
main.py             the same run as a terminal script
doc_comparer/
  config.py         load the YAML, substitute ${VAR}, validate
  corpus.py         a folder of PDFs as pages in memory, and as agent tools
  renderer.py       the live view of plan, tools and delegations
  agent.py          model, tracing, build the agent, stream a run
tests/              24 tests, no model or workspace needed
```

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

`agent_config.yaml` holds the main `system_prompt`, the `subagents` list
(`name`, `description`, `system_prompt`), the `question` the run starts from,
and every limit. `doc_comparer/config.py` only reads it. To change how the agent
behaves — phases, report shape, how aggressively it delegates — edit the YAML.

Adding a subagent is appending to that list. It shows up on the `task` tool
automatically.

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

Four phases, all defined in the YAML prompt:

1. **Survey** — read the opening pages of each document, write `/survey.md`.
2. **Frame** — derive 4–6 comparison questions from what was actually found,
   not a generic template. Written to `/questions.md`.
3. **Delegate** — one `doc-analyst` per document, in parallel. Each gets the
   questions in its task description and writes `/notes/<doc>.md`. Subagents
   can't see the main conversation, so the scratchpad is their only channel.
4. **Synthesize** — read all the notes, write `/COMPARISON.md`.

### Evidence rules

Every claim cites document and page (`NIST-AI-RMF p.14`). Unverifiable claims
are prefixed `UNVERIFIED:`. The rule that matters most:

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

**Verified** — 18 tests: config validation and env substitution, both provider
branches configured, PDF extraction with page-accurate citations, truncation
messages, name resolution, tools returning errors as text rather than raising,
and **one end-to-end run of the real graph** with a scripted model — real
deepagents middleware, real LangGraph, real tools — including a bad document
name surfacing as an error line instead of killing the run.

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
