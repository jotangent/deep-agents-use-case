# Architecture

Every part of this project that does the work: what it is for, what is in it,
and why it works the way it does. `README.md` is the short version for someone
who wants to run it; this is the long version for someone who wants to change
it.

---

## 1. The shape of the thing

The project reads a folder of related PDFs and writes one comparison report. It
does that with **two deep agents running as nodes of a LangGraph `StateGraph`**,
handing work to each other through a **scratchpad of files** rather than a
shared conversation. Between them, and after the second, sits a **human review
gate**: a node that pauses the run so a person can approve what the stage wrote,
edit it, or send the stage back to do it again.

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

    classDef builtin fill:#eef2f7,stroke:#64748b,stroke-width:1px;
    classDef stage fill:#e8f0fe,stroke:#1a73e8,stroke-width:2px;
    classDef sub fill:#fff4e5,stroke:#f59e0b,stroke-width:1px;
    classDef skill fill:#f3e8ff,stroke:#9333ea,stroke-width:1px;
    classDef gate fill:#dcfce7,stroke:#16a34a,stroke-width:2px;
    class ingest builtin;
    class stage_comparer,stage_writer stage;
    class sub_comparer_doc_analyst sub;
    class skills_comparer,skills_writer skill;
    class gate_comparer,gate_writer gate;
```

### What is in the repo

```
work_task01/
├── config.yaml           model, docs, run, review, langsmith, question
├── langgraph.json        the graphs LangGraph Studio can open
│
├── apps/
│   ├── streamlit_app.py  the Streamlit interface
│   └── cli.py            the same run as a terminal script
│
├── src/doc_comparer/
│   ├── agents/           ONE DIRECTORY PER AGENT — everything that agent is
│   │   ├── __init__.py   skill_files(), the Studio inputs helper
│   │   ├── registry.py   AGENTS: name -> build callable
│   │   ├── comparer/
│   │   │   ├── __init__.py       build(cfg, corpus, *, model, library)
│   │   │   ├── agent.yaml        reads/writes globs, skills, subagent dirs
│   │   │   ├── prompt.md         its system prompt
│   │   │   ├── task.md           its task prompt
│   │   │   ├── tools.py          TOOLS — private to this agent
│   │   │   ├── middleware.py     MIDDLEWARE — private to this agent
│   │   │   ├── skills/           document-triage/, handoff-notes/
│   │   │   └── subagents/doc_analyst/
│   │   │       ├── subagent.yaml name, description, skills
│   │   │       ├── prompt.md     its system prompt
│   │   │       ├── tools.py      TOOLS — private to this subagent
│   │   │       └── skills/       (empty — it uses its owners')
│   │   └── writer/       the identical file set: agent.yaml, prompt.md,
│   │                     task.md, tools.py, middleware.py, skills/, subagents/
│   │
│   ├── harness/          the reusable harness — names no agent
│   │   ├── model.py      make_model, the Azure deployment-name rule
│   │   ├── tracing.py    setup_langsmith
│   │   ├── skills.py     every skills/ root → per-agent scratchpad mounts
│   │   └── stream.py     stream any graph, run one bare agent
│   │
│   ├── shared/           what more than one agent needs
│   │   ├── tools/corpus.py   PDFs → pages in memory → three read-only tools
│   │   └── skills/evidence-citations/SKILL.md
│   │
│   ├── config.py         assembles config.yaml + every agent.yaml into one dict
│   ├── paths.py          every __file__-relative constant, resolved once
│   ├── state.py          FlowState, the scratchpad reducer, the glob select
│   ├── graph.py          the parent StateGraph and its stage contract
│   └── io/
│       ├── renderer.py   the live view of plans, tools and delegations
│       └── mermaid.py    draws the diagram above from the same config
│
├── tests/unit/ agents/ graph/   82 tests, no model or workspace
├── sample_docs/          a realistic corpus to point a run at   (gitignored)
├── COMPARISON.md         the report the last run wrote          (gitignored)
├── flow.mmd / .png / .svg  the diagram, regenerated from the config
├── .env                  provider credentials                   (gitignored)
├── .env.example          the committed template for it
├── requirements.txt      dependencies, annotated with why each is there
├── pyproject.toml        package metadata, the src layout, pytest config
├── README.md             what it does and how to run it
└── ARCHITECTURE.md       this file
```

An **agent is a directory**. Everything the `comparer` is lives in
`agents/comparer/`, and the `writer` has the identical file set beside it —
including the files it does not use, because a missing `tools.py` would make
"has this agent got private tools?" a question you answer by grepping, and an
empty `TOOLS` list makes it a file you open. The rest of the package is
mechanism that names no agent; `apps/` holds two interfaces onto the same run.

### The one idea worth understanding

**Behaviour is data; mechanism is code.** What each stage *is* is declared in
its own directory; how any stage runs is the rest of the package:

| Declared | Where | The package's role |
|---|---|---|
| What each stage is told to do | `agents/<role>/prompt.md` | passes it through |
| Which files cross each stage boundary | `agent.yaml` `reads` / `writes` | filters by them |
| Which procedures each agent can consult | `agent.yaml` `skills:` + `agents/<role>/skills/` | mounts them |
| Which subagents a stage may spawn | `agents/<role>/subagents/` | hands them to deepagents |

`config.py` merges all of that into one dict of exactly the shape the single
pre-split `agent_config.yaml` used to produce, which is what lets the graph, the
diagram and both front ends stay indifferent to how many files it took to
build.

The one thing the config does **not** declare is the graph. `build_flow()` in
`doc_comparer/graph.py` writes out the nodes and edges by hand, so the shape of
the run is readable in one place and a fan-out, a loop or a conditional edge is
an edit there rather than a config feature nobody has designed yet. Granting a
skill, adding a subagent, or changing the report's shape is still an edit to
YAML or Markdown alone.

### Three layers

Not two, once the agents got their own directories — and the directories say
which is which:

```
              interfaces        apps/cli.py        apps/streamlit_app.py
                                     \                    /
              orchestration     graph.py · state.py · config.py · io/
                                     \                    /
              per-agent         agents/comparer/    agents/writer/
              harness           prompt.md · agent.yaml · tools.py ·
                                middleware.py · skills/ · subagents/
                                     \                    /
              runtime           harness/  (model, tracing, skills, stream)
              harness                          +
                                deepagents  (the agent loop, in the lockfile)
```

| Layer | Owns | Changes when |
|---|---|---|
| Runtime harness | the agent loop, the scratchpad, delegation, `SkillsMiddleware` | you upgrade deepagents, or change how *every* agent is built |
| Per-agent harness | one agent's prompts, globs, tools, middleware, skills, subagents | you change what one agent does |
| Orchestration | the graph shape, the stage contract, the gates, the front ends | you add, reorder or branch a stage |

---

## 2. Root files

### `config.yaml` — 74 lines, everything that is not an agent

Loaded by `config.py`, which substitutes `${VAR}` and `${VAR:-default}` from the
environment before parsing the result. What each agent is lives beside its
prompts, in `agents/<name>/agent.yaml`; this file holds what is true of the
whole run.

Sections, in file order:

| Key | Contents |
|---|---|
| `model` | `provider` (`databricks` \| `azure_openai`) plus one block per provider — a Databricks serving-endpoint name, or an Azure deployment/api-version/model. |
| `docs` | Corpus limits: `max_page_chars` (4000), `max_read_pages` (25 per `read_document` call), `max_results` (60 per search). |
| `run` | `recursion_limit` (200 — LangGraph's default of 25 is far too low here), `show_thinking`, `truncate`. |
| `review` | `enabled`, and the `revision_prompt` a stage is given when a human sends it back. Honoured by `apps/streamlit_app.py`; `apps/cli.py` forces it off. |
| `langsmith` | `enabled` and `project`. Off by default. |
| `question` | The run's ask, shown to every stage under `## This run`. |

### `agents/<name>/agent.yaml` — what one agent is

| Key | Contents |
|---|---|
| `reads` / `writes` | The stage contract, as scratchpad globs. |
| `skills` | Names of skills, resolved against every `skills/` root at load time. |
| `report` | Optional. The file the flow lifts into parent state — `writer` only. |
| `model` | Optional. Merged over `config.yaml`'s `model:` block. |
| `subagents` | Directory names under this agent's `subagents/`. |

The prose is beside it: `prompt.md` is the system prompt, `task.md` the task
prompt the stage is invoked with. Each subagent gets the same treatment one
level down — `subagents/<dir>/subagent.yaml` (`name`, `description`, `skills`)
plus its own `prompt.md`. The directory name has to be importable
(`doc_analyst`); `subagent.yaml`'s `name:` is what the model calls
(`doc-analyst`), and it is the authoritative one.

Two conventions carry most of the design:

- **`reads` / `writes` are the stage contract.** A stage is invoked with only the
  scratchpad files its `reads` globs select, and only the files its `writes`
  globs claim are handed onward. The `comparer`'s `writes` deliberately excludes
  `/COMPARISON.md`: the prompt split ("you do not write the report") is only real
  because the contract enforces it.
- **A per-agent `model:` block merges over the top-level one**, so a stage names
  only the keys it wants to change — e.g. a cheap model for surveying and an
  expensive one for writing.
- **`review.revision_prompt` is behaviour, not mechanism.** What a stage is told
  when a human sends it back is a prompt in `config.yaml` with a `{comments}`
  placeholder, edited like any other prompt. `graph.py` only substitutes and
  prepends it.

**Deliberately absent:** `temperature` and `max_tokens`. Reasoning models reject
an explicit temperature on both providers, and an endpoint or deployment name
does not reveal which kind you have. Both are left at the model's own defaults;
pin them in `doc_comparer/harness/model.py` if you ever need to.

### `apps/cli.py` — 96 lines, the terminal interface

```bash
python apps/cli.py
```

`ask_for_corpus()` loops on `input()` until it gets a folder that yields a
readable `Corpus`, treating blank input, EOF and Ctrl-C as "leaving". `main()`
then loads the config, prints a banner (document count, provider, the flow's
stage names, tracing status, the corpus listing), builds the flow, streams it
through a `Renderer`, and writes `COMPARISON.md` at the **repo root** — not
beside itself in `apps/`, which is what `doc_comparer.paths.REPO_ROOT` is for.

Its second line after `load_config()` is `cfg["review"]["enabled"] = False`, and
the banner says so. A terminal script has nobody to show a review panel to, and
without that line it would hang on the first `interrupt()` with no indication of
why. The gates are a `streamlit_app.py` feature; this is where that is decided.

The report is pulled out of the **final parent state**, not off disk and not out
of any agent's return value — `final["files"]["/COMPARISON.md"]`. If that key is
missing the exit is non-zero and the error names every path the scratchpad *did*
hold, which is the difference between a debuggable failure and a silent one.

Exit codes: `0` success or user quit, `1` run failed or no report, `2` config
error, `130` Ctrl-C.

### `apps/streamlit_app.py` — 599 lines, the Streamlit interface

```bash
streamlit run apps/streamlit_app.py
```

Same config, same package, same flow as `apps/cli.py`. Two things differ: where the
run is watched, and that this is the interface with a human in front of it, so
it is the one that honours the review gates.

**A run is a phase, not a call.** Streamlit re-executes this file top to bottom
on every interaction, so a run that pauses cannot be one blocking call any more:

```
idle ──▶ running ──▶ paused ──▶ running ──▶ … ──▶ done
             │          │                          ▲
             └──────────┴── error ─────────────────┘
```

`st.session_state["phase"]` names where it is; each branch renders only its own
part of the page and ends by setting the next phase and calling `st.rerun()`.
Four things have to survive a rerun or the gates break, and each for its own
reason:

| In `session_state` | Why |
|---|---|
| the compiled `flow` | it holds the corpus in its node closures and its `MemorySaver` holds the checkpoints; rebuilding it orphans the paused run |
| the `corpus` | `corpus_from_uploads` would otherwise make a fresh tempdir and re-parse every PDF on every keystroke |
| a per-run `thread_id` (`uuid4`) | `stream()` defaults to `"compare"`, so two runs in one session would share checkpoints |
| the `LiveView` snapshot | a new `LiveView` is built on the far side of each rerun; without re-seeding, the log and plan reset at every gate |

**One panel per stage.** The page renders a section for every entry in `STAGES`,
in graph order, **all of them present from the first paint** — each with its own
plan, its own activity log, the files that stage wrote, a comments box and the
three review buttons. A stage's controls are disabled until that stage is the one
paused for review. The alternative, one panel that changes identity as the run
moves, hides the shape of the flow behind whatever is happening this second and
leaves nowhere to look back at what the comparer did while the writer runs.

`statuses(phase)` is the single place that decides which panel is live —
`waiting` / `running` / `review` / `done` per stage, derived from the phase, the
interrupt payload and the `reviews` list. Every widget's `disabled=` reads off
it, so there is one rule rather than one per button.

- **`LiveView(Renderer)`** — the interesting part. `Renderer` already prints to
  any file-like `out`, so `LiveView` *is* that sink: its `write()` accumulates
  bytes into lines and keeps only the last `tail` (60). The live view is
  therefore the terminal renderer reused verbatim, not a second implementation.
  Lines are bucketed **per stage** — `self.stage` is the bucket, and `Renderer`
  maintains it from the streamed namespace already — so each panel scrolls only
  its own work. Plans are bucketed the same way: `Renderer.last_todos` is one
  running value across the whole flow, and a change is attributed to whichever
  stage was streaming when it happened (by identity, since `last_todos` is only
  reassigned when the plan actually changed — otherwise the writer's panel would
  open showing the comparer's plan). Repaints are throttled to 5 Hz, because a
  fast run emits lines quicker than the browser can usefully repaint and painting
  per line makes the whole run crawl. `Renderer` is constructed with
  `show_plan=False` so the plan is repainted in place instead of a fresh PLAN box
  being appended on every change.
  `snapshot()` / `restore()` are the pair that carries all of that across a
  rerun — lines, plan, stage, stats and the set of paths already seen, so the
  final summary counts the whole run and not just its last leg.
- **The panels come off `STAGES`**, so a stage added to the graph gets its own
  section, its own log and its own review controls with no edit here. The
  sidebar's flow line uses `stage_names(cfg)`, which lists the gates only when
  they are enabled.
- **`stage_section(role, status, payload, rnd)`** renders one panel and returns
  its two painting slots plus the resume payload if a button was hit. Files come
  from the interrupt payload kept in `session_state["gates"][role]`, so a panel
  goes on showing what its stage produced long after that stage was approved —
  one `st.expander` per file, a `st.text_area` for the paths the payload lists as
  `editable` and `st.markdown` for the rest. The three buttons each build a
  resume payload and hand it back to the graph:

  ```python
  {"action": "approve"}
  {"action": "approve", "files": {path: edited_text, ...}}   # only the changed
  {"action": "revise",  "comments": text}
  ```

  Widget keys carry the role and a **round counter**, not just the path. A revise
  loop shows the same stage and the same filenames again, and a reused key would
  make Streamlit keep the previous round's text instead of the new payload's.
  An approval carrying edits is written back into the stored payload, so the
  panel keeps showing what actually went forward rather than what the agent
  originally wrote.
- **`cached_corpus(key, build)`** keys the corpus on the uploaded filenames and
  sizes (or the folder path) so it is built once per distinct source.
- **`corpus_from_uploads()`** materialises uploaded PDFs into a temp folder,
  because `Corpus` reads a folder rather than bytes. Uploads are what a hosted
  deployment needs — there is no user filesystem to point at.
- **`extract_report()`** returns `(text, all_paths)` so a missing report can say
  what the agent wrote instead.

Page layout: a sidebar showing the resolved model, run controls, tracing status
and the flow (the stages from `STAGES`, their subagents and skills from the
config); then **Documents → Question → Compare documents** at the top, so the
button that starts a run is the first thing under the upload; then one panel per
stage; then the finished report with a download button, with the review history,
stage notes and the whole run's activity log in expanders underneath.

The panels have to be laid out **before** the stream starts, not after: the
script blocks inside `stream()` for the length of a leg, so the slots it paints
into must already exist. That is why the phase branches sit at the bottom of the
file and the sections above them.

`COMPARISON.md` is written to disk, and the download button offered, **only past
the last gate**. Writing it when the writer finished would put a file on disk
that the human then sends back for revision.

### `pyproject.toml` / `requirements.txt` / `uv.lock`

`pyproject.toml` declares the package metadata and dependencies for `uv` /
`pip install -e .`, the **src layout** (`packages.find where = ["src"]`, plus
`package-data` so the prompts and skills ship with the package), and pytest's
`pythonpath` / `testpaths`. The editable install is the documented dev step: the
package lives under `src/`, so `apps/cli.py` only resolves `doc_comparer` once
it is installed, and there is deliberately no `sys.path` manipulation in
`apps/`. `uv.lock` is the resolved lockfile. `requirements.txt` is the
same dependency set annotated with *why* each entry is there and which ones are
optional — both provider integrations are listed, and you only need the one your
`MODEL_PROVIDER` names. Python ≥ 3.11. Pinned against deepagents 0.7.8,
langchain 1.3, langgraph 1.2.

### `langgraph.json`

Names the graphs LangGraph Studio can open: the parent `flow`, and each agent on
its own, so a single stage can be debugged without the graph around it. Each
entry points at a zero-argument factory (`studio_flow`, `studio_build`) because
Studio calls a factory with no arguments and both `build_flow` and `build` need a
config and a Corpus; the folder comes from `DOC_FOLDER`. Neither signature
changed to accommodate it.

### `.env` / `.env.example`

`.env.example` is the committed template; `.env` is the real one and is
gitignored. Every variable in the example is one `config.yaml` or an `agent.yaml`
actually substitutes: `MODEL_PROVIDER`, the Databricks host/token/endpoint, the four
Azure OpenAI values, and the three LangSmith ones. `load_config()` calls
`load_dotenv(..., override=False)`, so nothing needs exporting and anything
already exported in your shell wins over the file.

### `.gitignore`

Ignores secrets (`.env`, `.env.*` except the example, `.streamlit/secrets.toml`),
virtualenvs, Python and tool caches, the generated `COMPARISON.md`, the document
corpora (`sample_docs/`, `docs/`) — PDFs are inputs, often large and often not
yours to redistribute — and `REFACTOR_PROMPT.md`, the one-off brief for the
restructure.

### `README.md`

The user-facing document: what it does, how to set it up, how to read the live
activity view, and the three requirements the project was built against
(LangSmith tracing, YAML-defined agents, a choice of two providers).

### `COMPARISON.md`

Output, not source. Written by the last run of either interface, and gitignored.

### `sample_docs/`

Two real AI-governance PDFs — Singapore's *Model AI Governance Framework for
Generative AI* (June 2024) and *NIST AI 100-1* (the AI Risk Management
Framework) — kept as a realistic corpus to point a run at. Gitignored.

---

## 3. `src/doc_comparer/` — the package

Orchestration, a reusable harness, and one directory per agent. No module
outside `agents/` names a stage except `graph.py`, which wires them by hand, and
that is deliberate.

### `__init__.py` — 43 lines

A layer map in the docstring and a curated re-export, so both interfaces import
from `doc_comparer` rather than reaching into submodules. Exports
`load_config`, `Corpus`, `make_doc_tools`, `Renderer`, `Skill`, `load_library`,
`mount`, `resolve`, `AGENTS`, `skill_files`, `run`, `stream`, `setup_langsmith`,
`FlowState`, `file_merge`, `select`, `GATES`, `STAGES`, `build_flow`,
`pending_review`, `run_flow`, `stage_names`.

An agent's own `tools.py`, `middleware.py`, `prompt.md` and `task.md` are
deliberately **not** exported, and nothing outside `agents/<name>/` imports
them. The graph reaches every agent through `agents/registry.py`.

### `paths.py` — 19 lines

Every `__file__`-relative constant, resolved once: `PACKAGE_DIR`, `REPO_ROOT`,
`CONFIG_PATH`, `ENV_PATH`, `AGENTS_DIR`, `SHARED_SKILLS_DIR`. They are in one
place because they are the constants that break silently — a wrong parent count
does not raise at import time, it resolves to a directory that is not there, and
surfaces as a missing config or a report written into `apps/`.

### `config.py` — 174 lines

**Purpose:** turn `config.yaml` plus every agent directory into one validated
dict, and fail loudly at load time rather than minutes into a paid run.

The dict's shape is the invariant the rest of the project rests on. It is
exactly what the single pre-split `agent_config.yaml` used to produce, key for
key, which
is why splitting the file needed no change to `graph.py`, `io/mermaid.py` or
either front end.

- `load_config(path, skills_roots, *, agents_dir)` — calls `load_dotenv` first so
  credentials are in `os.environ` before substitution, then walks each parsed
  YAML recursively substituting `${VAR}` and `${VAR:-default}` via the `_ENV`
  regex, then reads every `agents/<name>/` with an `agent.yaml` into
  `cfg["agents"]`, then checks the required top-level keys, then normalises the
  LangSmith `enabled` flag from any of `1/true/yes/on`, then does the same for
  `review.enabled` — **defaulting the whole `review:` block when it is absent**,
  so a config written before the gates existed still loads and still runs
  straight through — and finally hands off to `_normalize()`. Substitution
  applies to the YAML files only; the prompts are prose and go in verbatim.
  `skills_roots` and `agents_dir` are injectable so a test can point the loader
  at a throwaway tree.
- `_load_agent` / `_load_subagent` — one directory each. The YAML holds the
  contract, the prompts are files beside it, and `subagents:` names directories
  rather than declaring specs, so a subagent cannot be declared in one place and
  defined in another. A missing prompt file reads as `""`, which `_normalize`
  then rejects with the agent and the missing key named.
- `DEFAULT_REVISION_PROMPT` — the floor used only when `review:` names no
  `revision_prompt` of its own, so a stage asked to revise is never handed the
  human's comments with no instruction attached.
- `_normalize(cfg, library)` — the validation and defaulting pass. For each
  agent it requires `system_prompt` and `task_prompt`; defaults `reads` (`[]`),
  `writes` (`["/*"]`), `subagents` (`[]`), `skills` (`[]`); merges the per-agent
  `model` override over the top-level block; and resolves every named skill. For
  each of that agent's subagents it requires `name`, `description` and
  `system_prompt`, defaults `skills`, and resolves those names too.

Three classes of typo are therefore caught before a provider is ever contacted:
a half-written agent directory, a malformed subagent, and an unknown skill. The
stage list is not validated here because it is not declared here — it is
`STAGES` and the wiring in `graph.py`.

### `shared/tools/corpus.py` — 156 lines

**Purpose:** a folder of PDFs as pages in memory, and the three read-only tools
that expose them. Pure — no model, no network — so it can be exercised on its
own, without a provider.

`class Corpus`:

- `__init__(folder, cfg)` resolves and validates the folder, reads the three
  limits out of the `docs:` config block, and calls `_load()`.
- `_load()` uses `pypdf.PdfReader` on every `*.pdf` in sorted order, extracting
  each page's text truncated to `max_page_chars`, keyed by the file stem. **Page
  numbers are preserved**, which is the whole point for policy documents: a
  claim without a page is unusable. A corrupt or image-only PDF is caught per
  file and stored as a one-page `[could not extract text: ...]` rather than
  killing the run.
- `resolve(name)` accepts a stem, a filename with `.pdf`, a case-insensitive
  match or a unique substring — and raises with the alternatives listed when the
  name is unknown, or with the candidates listed when it is ambiguous.
- `listing()` — one line per document, `name — N pages`, annotated with how many
  pages had no extractable text. That count appears in the opening banner, so a
  scanned PDF is visible before the run gets far.
- `read(name, start_page, end_page)` — pages with `--- <name> p.<n> ---` markers,
  clamped to the document, capped at `max_read_pages`. Past the end returns an
  explanation rather than an error. When it truncates it says which `start_page`
  to continue at *and* that anything inferred about unread pages must be marked
  `UNVERIFIED`.
- `search(name, query)` — case-insensitive regex over every line, returning
  `<doc> p.<n>: <line>` — deliberately the same citation format the report needs.
  Optionally scoped to one document. Capped at `max_results`. A no-match result
  is not silent: it says this is evidence the *phrasing* is absent, not the
  concept, and to try synonyms first.

`make_doc_tools(corpus)` wraps the three operations as LangChain `@tool`s
(`list_documents`, `read_document`, `search_documents`). Every one goes through
`guard()`, which returns `f"ERROR: {e}"` as text instead of raising — a model can
read an error message and correct itself, but an exception kills the run. The
docstrings are prompt surface, and say what to call first and when to search
before reading.

### `harness/skills.py` — 202 lines

**Purpose:** the skills library, and the mount that makes a skill visible to
exactly one agent.

A skill is a folder holding a `SKILL.md` with YAML frontmatter (`name`,
`description`) plus any supporting files. deepagents' `SkillsMiddleware` puts
each skill's *name and description* in the system prompt and lets the agent
`read_file` the body only when it decides the skill applies — **progressive
disclosure**, so a 100-line procedure costs two lines of context until it is
needed.

- `MOUNT` (`/skills`), `MAX_SUPPORT_BYTES` (64 KB), `SUPPORT_SUFFIXES` —
  supporting files are mounted alongside `SKILL.md` so a skill can ship a
  checklist or template; anything binary or larger is skipped, because skills are
  instructions, not data.
- `@dataclass(frozen=True) Skill` — `name`, `description`, `folder`, `files`
  (relative path → text), `body` (SKILL.md with the frontmatter stripped).
- `_read_skill(folder)` parses the frontmatter with the `_FRONTMATTER` regex and
  `yaml.safe_load`, requires both `name` and `description`, requires the name to
  be `lowercase-with-hyphens`, and **requires the name to match the folder
  name** — otherwise a config naming either one looks correct and only one
  works. Every error names the file.
  - `files["SKILL.md"]` holds the file **verbatim, frontmatter included**.
    `SkillsMiddleware` re-parses the frontmatter out of the backend to build the
    prompt's skill list; mount a stripped body and every skill is silently
    skipped as *"no valid YAML frontmatter found"*.
- `default_roots()` → every place a skill can live: `shared/skills/`, then each
  `agents/*/skills/`, then each `agents/*/subagents/*/skills/`.
- `load_library(roots)` → `{name: Skill}`, merged across those roots. `roots`
  also accepts a single path, which is how a test points it at a throwaway
  folder. A missing root is skipped, not an error: an agent with no skills of its
  own still has the folder, and a project with no skills yet is a valid project.
  A name defined in **two** roots is a hard error naming both paths — a skill
  belongs to one owner, and silent shadowing is the exact bug that owning a skill
  per agent is meant to prevent.
- `resolve(names, library)` → `list[Skill]`, raising with the available names
  listed. Called from `_normalize`, so a typo surfaces at config load.
- `mount(owned, mount_at)` → the `files` dict an agent is invoked with. `owned`
  maps an **owner** — an agent role or a subagent name — to its skills, and each
  owner gets its own namespace:

  ```
  /skills/comparer/document-triage/SKILL.md
  /skills/comparer/handoff-notes/SKILL.md
  /skills/doc-analyst/document-triage/SKILL.md
  /skills/doc-analyst/evidence-citations/SKILL.md
  ```

  Namespacing is what makes the grant **per-agent rather than per-run**. A
  subagent inherits its parent's whole state, so all four files above are in
  scope during a comparer run — but the comparer's source is
  `/skills/comparer/` and the analyst's is `/skills/doc-analyst/`, so neither
  sees the other's list.
- `source_path(owner)` → `/skills/<owner>/`, the value passed as deepagents'
  `skills=` source.
- `is_mounted(path)` → whether a scratchpad path is a mounted skill. Used by
  `graph.py` to keep the mount out of the checkpoint and by `io/renderer.py` to
  keep it out of the activity log — it is an *input* to a stage, not the agent's
  work.

**Where a skill lives is who owns it.** A skill used by one agent sits in that
agent's `skills/`; it is promoted to `shared/skills/` only when a *second agent
package* needs it. Today that is one skill:

| Skill | Used by | Home |
|---|---|---|
| `document-triage` | `comparer` and its own `doc-analyst` | `agents/comparer/skills/` |
| `handoff-notes` | `comparer` | `agents/comparer/skills/` |
| `comparison-report` | `writer` | `agents/writer/skills/` |
| `evidence-citations` | `doc-analyst` **and** `writer` | `shared/skills/` |

Adding a skill is a folder in an agent's `skills/` plus a name in its
`agent.yaml`. No code.

### `harness/model.py` — 47 lines and `harness/tracing.py` — 24 lines

**Purpose:** the chat model, and turning tracing on. Neither names an agent.

- `make_model(cfg)` — `ChatDatabricks(model=endpoint)` or
  `AzureChatOpenAI(azure_deployment=..., api_version=..., **_azure_model_name())`.
  Both branches return an *instance* rather than a `"provider:model"` string,
  because deepagents has no native `databricks:` provider string yet
  ([langchain-ai/deepagents#2262](https://github.com/langchain-ai/deepagents/issues/2262));
  `create_deep_agent`'s `model` accepts `str | BaseChatModel | None`.
- `_azure_model_name(az)` — returns `{"model": name}` or `{}`. Azure is given a
  *deployment* name, which is arbitrary, so nothing can infer the model from it.
  An explicit `AZURE_OPENAI_MODEL` wins; otherwise the deployment name is used
  only when it starts with a family langchain has rules for (`gpt-5`, `o1`, `o3`,
  `o4`). `model` is sent in the request body, so a deployment called `prod-v2`
  must not leak into it.
- `setup_langsmith(cfg)` (in `tracing.py`) — sets `LANGSMITH_TRACING` / `LANGSMITH_PROJECT` and
  returns a one-line status for the banner. Nothing in the package imports
  langsmith or passes callbacks: LangChain auto-instruments from environment
  variables, so turning tracing on is a config change, not a code change.
  Enabled without a key degrades to off and says so, rather than dying. The
  docstring carries the warning that trace payloads include tool outputs — here,
  document text.

### `harness/stream.py` — 39 lines

**Purpose:** stream any graph, or one bare agent, through a `Renderer`.

- `stream(graph, inputs, cfg, renderer)` — streams with
  `stream_mode=["updates", "values"]` and **`subgraphs=True`**, which is what
  makes a staged agent's work visible: events from inside a node-invoked agent
  surface with a namespace, which the renderer turns into a stage banner and an
  indent. Returns the last top-level `values` payload as the final state.
- `run(agent, question, cfg, renderer, files)` — streams one bare agent without
  the flow around it. `files` seeds the scratchpad; pass `skill_files(cfg, role)`
  here or the agent's skills will not be in its prompt.

### `agents/` — one directory per agent

`agents/__init__.py` (64 lines) holds only what every agent shares:

- `skill_files(cfg, role, library)` — the mount for a role **and every subagent
  it can spawn**, because a subagent inherits the parent's state and cannot mount
  anything itself. Whoever builds the parent must mount the children's skills.
- `studio_inputs()` — `(cfg, corpus)` for the zero-argument Studio factories.

`agents/registry.py` (15 lines) is `AGENTS`, a dict from name to build callable.
An explicit dict, not a directory scan: the set of agents the graph can wire is
worth reading in one line, and a half-written agent directory should not become
a runnable stage by existing.

#### The uniform agent contract

Every `agents/<name>/__init__.py` exposes exactly one public callable, with the
same signature:

```python
def build(cfg: dict, corpus: Corpus, *, model=None, library=None):
    """Assemble this agent. Returns a compiled deep agent graph."""
```

It assembles one `create_deep_agent`:

- `model` is injectable — a caller can pass an instance instead of having one
  built from the provider config.
- `tools=[*make_doc_tools(corpus), *TOOLS]`, where `TOOLS` is this directory's
  own `tools.py`.
- `system_prompt` = a generated `# This run` corpus header + this agent's
  `prompt.md`.
- `subagents` — each spec read from this agent's `subagents/` directory, with its
  `skills:` *list of names* swapped for the one *source path* that holds them,
  which is the shape deepagents' `SubAgent` spec expects. A subagent gets **no
  `tools` key** unless its own `tools.py` is non-empty: omitting it makes it
  inherit the parent's tools, including the scratchpad it needs to write notes
  to. `tools=[]` would *strip* those rather than add nothing, which is why the
  key is set conditionally and never passed through empty.
- `skills=[source_path(role)]` — or `None` when the agent has none, because an
  empty source list still prints a Skills System block telling the model to go
  create some.
- `middleware=[TodoListMiddleware(), *MIDDLEWARE]` — **`write_todos` is opt-in**
  in deepagents 0.7.x. A bare `create_deep_agent()` gives you the filesystem
  tools and `task` but *not* `write_todos`, and without it there is no plan to
  render. `MIDDLEWARE` is this directory's own `middleware.py`.
- **No checkpointer** — it belongs on the parent flow, which each agent inherits
  as a subgraph. Passing one to both opens a second namespace.

#### The rule about empty parts

Every agent directory has the same eight entries, and every subagent directory
the same four, whether or not each is used:

| Entry | If unused |
|---|---|
| `__init__.py` | always real — `build()` |
| `agent.yaml` | always real |
| `prompt.md` | always real |
| `task.md` | always real |
| `tools.py` | `TOOLS: list = []` |
| `middleware.py` | `MIDDLEWARE: list = []` |
| `skills/` | `.gitkeep` + a one-line `README.md` |
| `subagents/` | `.gitkeep` + a one-line `README.md` |

A missing file must never be how you learn an agent has no tools. An explicitly
empty one is the signal — identical shape everywhere, so you always know where
to look, and adding a tool later is an edit rather than a new file.

Today `comparer` has real `skills/` and `subagents/`; `writer` has real
`skills/` and an empty `subagents/`; `doc_analyst` has an empty `skills/`. Both
`tools.py` and both `middleware.py` are the stubs.

### `state.py` — 49 lines

**Purpose:** what crosses a stage boundary, and the two functions that decide
it. Apart from `graph.py` because it is the shape of the data, not the wiring: a
front end can reason about a checkpoint without importing the graph.

- `file_merge(left, right)` — the reducer on the `files` channel. Merges one
  stage's writes into the scratchpad and **treats a `None` value as a delete**,
  matching deepagents' own delta semantics. A plain dict channel would let each
  stage clobber the last one's work; storing the `None` would hand the next stage
  a broken entry.
- `class FlowState(TypedDict)` — what crosses a stage boundary and nothing more:
  `question`, `folder`, `files` (reduced by `file_merge`), `stage_notes` and
  `reviews` (both reduced by `operator.add`), `report`. **The `Corpus` is
  deliberately absent**: it is megabytes of extracted PDF text and would land in
  every checkpoint. Only `folder` is kept, which is enough to rebuild it
  deterministically with no model and no network. `reviews` is one
  `{"stage", "action", "comments"}` dict per gate answered, and it is what the
  routing reads: a stage knows it is revising because its own `revise` entries
  are in there.
- `select(files, globs)` — the files matching any glob, via `fnmatch`. This one
  function *is* the stage contract.

### `graph.py` — 249 lines

**Purpose:** the parent graph, wired by hand. `ingest` is built in — it is the
one node that is mechanism rather than behaviour — and the stages after it are
written out as nodes and edges in `build_flow`.

- `ingest_node(corpus)` — records the folder and each document's page count into
  `stage_notes`. The text itself stays in the closure, never in state.
- `revisions(state, role)` — the `revise` entries in `state["reviews"]` that
  belong to this role, oldest first. One line, but it is the whole revise
  mechanism: everything else keys off whether this list is empty.
- `deep_node(role, cfg, corpus, model, library)` — one deep agent as a graph
  node. It builds the agent by looking `role` up in `AGENTS` — `graph.py` never
  imports an agent module directly — invokes it with a **fresh message list** (task
  prompt + `## This run` + the question), its mounted skills, and the files its
  `reads` globs select; then returns only the files its `writes` globs claim,
  with mounted skill paths stripped even if a permissive glob would match them.
  If the agent declares `report:`, that file's content is also lifted into
  `state["report"]`.

  **On a revision two things change.** The selection widens from `reads` to
  `reads + writes`, so the stage is handed its own previous output — not
  optional, because `comparer` has `reads: []` and would otherwise be asked to
  fix a draft it cannot see. And `review.revision_prompt` is prepended to the
  task prompt with the latest round's comments substituted in, by `str.replace`
  rather than `str.format`: a prompt is free text and may hold braces of its own.
  Only the latest round's comments are sent, because the earlier ones were
  already addressed in the files it is being handed.
- `gate_node(role, cfg, next_role)` — the human gate that follows a stage.
  Returns `{}` immediately when `review.enabled` is false; otherwise calls
  LangGraph's `interrupt()` with the stage's name, every file it wrote, and the
  subset that may be edited. **Editable is derived, never named**: the next
  stage's `reads` globs, or for the last gate the stage's own `writes`. On
  resume it records the answer into `reviews` and, if the human edited anything,
  merges the new text back over the existing `FileData` entries so the rest of
  each entry survives.

  **Why it is a node of its own** rather than a tail on `deep_node`: LangGraph
  re-executes a node from the top when you resume it. A gate at the end of
  `deep_node` would re-run the entire deep agent — every PDF read, every
  delegation — on every Approve. Here, running twice costs a dict comprehension.
  That constraint is also why the gate does nothing else.
- `gate_route(role, next_node)` — the conditional edge: back to `role` when the
  last review says `revise`, otherwise onward. With the gates disabled there are
  no reviews at all, so it always routes onward.
- `pending_review(flow, thread_id)` — the interrupt payload if the flow is
  paused, else `None`, read off `get_state(config).interrupts` (langgraph 1.2's
  flat view over `.tasks[*].interrupts`). This is how a front end asks "did it
  stop, and what for?" after streaming a leg.
- `STAGES` → `["comparer", "writer"]` — the stages `build_flow` wires, in order.
  It is what the terminal banner and the Streamlit sidebar list; keep it in step
  with the wiring below.
- `GATES` → `{"comparer": "review_compare", "writer": "review_report"}` — the
  gate node that follows each stage. Also in step with the wiring.
- `stage_names(cfg=None)` → every node in order, which is what a front end
  labels. The gates are listed only when `cfg` says they can actually pause, so
  the breadcrumb matches the run rather than the wiring; no `cfg` means no gates,
  which is the shape `apps/cli.py` prints.
- `build_flow(cfg, corpus, models, checkpointer, library)` — the graph, spelled
  out: `START → ingest → comparer → review_compare → writer → review_report →
  END`, with a conditional edge out of each gate back to the stage it judges.
  Compiles with a `MemorySaver` unless one is passed. The checkpointer goes on
  the parent **only**. `models` maps a role to a model instance, and `library` to
  a skill library, so both can be supplied instead of built — which is how a
  caller drives the graph without a provider or the real skills on disk.

  The gates are **always wired**; `review.enabled` decides only whether they
  pause. A disabled gate is a no-op node that routes straight on, so the
  disabled graph is the old linear one with two cheap extra hops in it — one
  shape to reason about instead of two.
- `run_flow(flow, question, cfg, renderer)` — seeds
  `{question, files, stage_notes, reviews}` and streams. It returns when the flow
  ends *or* when a gate pauses; `pending_review` tells the caller which.
- `studio_flow()` — a zero-argument wrapper for LangGraph Studio, named in
  `langgraph.json`. Studio loads a graph by calling a factory with no arguments,
  and `build_flow` needs a loaded config and a built Corpus, so this reads the
  config and builds the corpus from `DOC_FOLDER`. `build_flow` itself is
  unchanged — this is a wrapper, not a signature change. Each agent's
  `studio_build()` does the same one level down, so an agent can be opened and
  debugged alone.

**Why the graph is written out rather than read off the config.** A list in YAML
can only ever describe a straight chain. The moment a stage has to fan out over
documents, loop until a check passes, or branch on what the last stage produced,
that list becomes a config language for graphs — and LangGraph already is one.
Keeping the wiring in Python means the shape of the run is readable in one
place, and a new shape is `add_conditional_edges` rather than new YAML. What
stays in the config is everything `deep_node` needs to run *a* stage, which is
why adding one is a directory under `agents/`, a line in `registry.py`, plus a
node and an edge — node building, the reads/writes contract and skill mounting
are already per-role.

**Why the scratchpad rather than the message list.** Each stage starts from an
empty conversation. That keeps every stage's context small, makes the handoff
explicit and inspectable, and gives the checkpointer something small to store. It
is also exactly what deepagents already does for its own subagents — the graph
applies the same idea one level up.

**Why the boundary is checkpointed.** The compare stage reads the PDFs and
delegates to one analyst per document; that is the expensive part of the run. If
the write stage dies, resuming the same `thread_id` with `invoke(None, config)`
picks up after `compare` without re-reading a single PDF: the comparer's
`/handoff.md` is already in the checkpoint, so only the writer runs again. The
review gates are the same mechanism used deliberately rather than in recovery —
an `interrupt()` is a checkpoint the run waits at, and `Command(resume=...)`
is the same continuation a crashed run gets.

### `io/renderer.py` — 122 lines

**Purpose:** watching the agent think. Consumes the `(namespace, mode, payload)`
events `stream()` produces and prints a readable trace.

- `MARKS` — `○ ◐ ●` for pending / in progress / done.
- `SCRATCH` — the filesystem tool names, so they render with `▤` and document
  reads render with `◆`.
- `Renderer.handle(ns, chunk)` — the dispatcher.
  - **Stage banners.** `ns[0]` is `"<stage>:<uuid>"`; the uuid changes per
    invocation, so the banner keys on the stage name alone and fires once per
    stage.
  - **Indent** is `"  │ " * (len(ns) - 1)`. Since the agents became nodes of a
    parent flow the namespace gained a level, so this keeps nesting reading
    exactly as it did when there was one agent at the root. Indented `│` lines
    are literally work happening inside a subagent's isolated context — the
    clearest way to see why delegation keeps the main context small.
  - **The plan** comes from the `todos` state key and is reprinted only when it
    changes. A front end that paints it itself sets `show_plan=False`;
    `last_todos` still updates.
  - **Scratchpad lines** come from the `files` key, skipping `is_mounted()`
    paths.
  - **Messages** go to `_msg()`: `task` calls render as `⇗ DELEGATE → <name>`
    and their returns as `⇙ returned from <name> (N chars)` by matching
    `tool_call_id`; `write_todos` is suppressed because it is shown as the PLAN
    panel; tool results starting `ERROR:` render as `✗` and increment the error
    count.
- `out` is resolved per call rather than bound at definition time — a default of
  `sys.stdout` would capture the original stream and ignore any later
  redirection.
- `summary()` — `N tool calls, N delegations, N scratchpad files, N tool errors`.

---

## 4. The loops at runtime

Sections 1-3 describe what the parts *are*. This is what actually happens when
you press go: three nested loops, two isolation boundaries, and one exit
condition.

The traces below are illustrative — turn counts vary with the model and the
corpus. The *shape* is what matters.

### The loop every agent runs

Parent or subagent, deepagents runs the same loop:

```python
while True:
    response = model.invoke(messages)        # one "turn"
    messages.append(response)

    if not response.tool_calls:              # <-- THE ONLY EXIT
        break

    for call in response.tool_calls:         # parallel if several were emitted
        messages.append(ToolMessage(execute(call)))
```

Three consequences, all of which show up in the traces below:

- **The exit is "the model replied with no tool calls."** Not "the todos are
  done", not "the file was written". An agent that writes `/COMPARISON.md` and
  then calls one more tool keeps going. This is why `TodoListMiddleware` insists
  the final answer goes in a message *after* the last `write_todos` call.
- **Messages only grow.** Every tool result stays in context for the rest of the
  loop, so a `read_document` returning 25 pages costs those tokens on every
  subsequent turn — not once. That pressure is what `document-triage` exists to
  relieve, and what `docs.max_read_pages` bounds.
- **`run.recursion_limit` counts graph steps, not turns.** One model call plus
  one tool batch is roughly two steps, so the default 200 is about 100 turns. It
  is a runaway guard, not a budget to sit near.

### Loop 1 — `comparer`

Tools in scope: the three document tools, the seven scratchpad tools,
`write_todos`, and `task`.

```
turn 1   write_todos([survey, frame, delegate, handoff])
turn 2   read_file("/skills/comparer/document-triage/SKILL.md")   <- skill body
turn 3   list_documents()
turn 4   read_document("NIST.AI.100-1", 1, 6)
         read_document("Model-AI-Governance-...", 1, 6)           <- same turn
turn 5   write_file("/survey.md", ...)
turn 6   write_todos([done survey, doing frame, ...])
turn 7   write_file("/questions.md", ...)
turn 8   task(doc-analyst, "NIST.AI.100-1 ... Q1-Q5 ... /notes/NIST.AI.100-1.md")
         task(doc-analyst, "Model-AI-... ... Q1-Q5 ... /notes/Model-AI-....md")
              ^ BOTH calls in ONE turn -- that is what makes them concurrent
              ^ the turn blocks until both nested loops finish
turn 9   read_file("/skills/comparer/handoff-notes/SKILL.md")
turn 10  write_file("/handoff.md", ...)
turn 11  AIMessage, no tool calls -> EXIT
```

The expensive turn is 8, and note what comes back from it: about twenty lines of
text. The comparer never sees a page of either PDF from the delegation — that is
the context isolation being paid for.

The comparer's `prompt.md` says *"spawn one `doc-analyst` per document, together
so they run concurrently"*, and that wording is load-bearing: it asks the model to emit
both `task` calls in a single response. Two separate turns would serialize them.

### Loop 2 — `doc-analyst` (one per document, nested)

The whole of this loop runs *inside* turn 8 above. From the comparer's point of
view `task(...)` is one tool call that takes a while and returns ten lines.

```
turn 1   read_file("/skills/doc-analyst/document-triage/SKILL.md")
         read_file("/skills/doc-analyst/evidence-citations/SKILL.md")
turn 2   list_documents()
turn 3   search_documents("risk (management|assessment)", "NIST.AI.100-1")
turn 4   read_document("NIST.AI.100-1", 12, 19)
turn 5   search_documents("govern|accountab", "NIST.AI.100-1")
turn 6   read_document("NIST.AI.100-1", 24, 31)
  ...    (search -> read, once per question)
turn 12  write_file("/notes/NIST.AI.100-1.md", ...)
turn 13  AIMessage, 10 lines -> EXIT
              ^ this text becomes the ToolMessage the comparer reads
```

Fresh context window; cannot see the comparer's conversation; shares the same
`files` dict, which is how the notes get back.

**Search, then read only the hits** is the shape `document-triage` teaches.
Reading a 60-page policy document front to back would fill the window before
question three.

### Loop 3 — `writer`

A separate graph node, so a separate invocation with a fresh message list,
seeded with the comparer's files filtered by the `writer.reads` globs.

```
turn 1   write_todos([read notes, settle disputes, write report])
turn 2   read_file("/skills/writer/comparison-report/SKILL.md")
         read_file("/skills/writer/evidence-citations/SKILL.md")
turn 3   ls("/")                       <- survey, questions, notes/*, handoff
turn 4   read_file("/handoff.md")
turn 5   read_file("/notes/NIST.AI.100-1.md")
         read_file("/notes/Model-AI-Governance-....md")
turn 6   read_file("/survey.md"); read_file("/questions.md")

         -- the part only this agent can do --
turn 7   search_documents("third.part(y|ies) audit", "NIST.AI.100-1")
turn 8   read_document("NIST.AI.100-1", 33, 36)     <- settling a dispute
                                                       against the SOURCE
turn 9   write_file("/COMPARISON.md", ...)
turn 10  AIMessage -> EXIT
```

Turns 7-8 are why the writer keeps the document tools. Without them it can only
report *"analyst A said X, analyst B said Y"* — the notes become the evidence,
which is exactly what `evidence-citations` forbids.

### How the three nest

```
flow.stream()
|
+- ingest                       no model, no loop, one function call
|
+- comparer  ---------------------------------------- node
|   \- comparer loop (~11 turns)
|        \- turn 8: task x2
|             +- doc-analyst loop (~13 turns)   <- own context window
|             \- doc-analyst loop (~15 turns)   <- own context window
|
+- review_compare  ---------------------------------- node
|      interrupt() — no model, no loop; the run stops here until a
|      human answers, and may send it back to `comparer` above
|
+- writer  ------------------------------------------ node
|   \- writer loop (~10 turns)                  <- fresh conversation
|
+- review_report  ----------------------------------- node
       interrupt() — same, and the last thing before END
```

Three isolation mechanisms, and the differences matter:

| Boundary | Mechanism | Nested how | What crosses |
|---|---|---|---|
| `comparer` ↔ `doc-analyst` | the `task` tool | in time — parent blocks | the task description in; a ≤10-line return value out; `files` shared throughout |
| `comparer` ↔ `writer` | a graph edge | sequentially — nothing blocks | only the `files` the `reads`/`writes` globs select |
| `writer` ↔ the human | `interrupt()` on a gate node | not nested at all — the process is free to exit | the stage's `writes` out to the panel; an action, comments and any edited files back in |

The third is the only boundary that can outlive the process. An `interrupt()`
leaves a checkpoint and returns; what resumes the run is a `Command(resume=...)`
on the same `thread_id`, which is why the compiled flow and that id are the two
things the Streamlit app guards most carefully in `session_state`.

The second boundary is the stricter one. The comparer at least receives a return
value from each analyst. The writer receives **nothing** from the comparer except
the scratchpad — which is why `/handoff.md` is mandatory rather than nice to
have, and why the comparer's `prompt.md` spends a whole section on it.

### Reading it in the terminal

`io/renderer.py` maps onto the loop directly, so a live run is legible as turns:

```
┌ PLAN ───────────────      write_todos fired; ● ◐ ○ are todo statuses
◆ read_document(...)        a document tool call
▤ scratchpad created ...    a change to the files dict
💭 ...                      an AIMessage with text but no tool calls
⇗ DELEGATE → doc-analyst    a task call — a nested loop is starting
  │ ...                     indent = namespace depth = you are inside it
⇙ returned from ...         the nested loop exited; N chars came back
```

Every `◆` is one entry in a tool-call batch; every `💭` is a turn that called
nothing, and the last `💭` of a stage is that loop's exit.

The gates emit none of this: they call no model and no tools, and the terminal
run turns them off anyway. In the app they show up as the run stopping and the
review panel replacing the live view — and, in the activity log, a single
`── approve at comparer ──` separator marking where one leg ended and the next
began.

### Two knobs that change loop shape

- **Skills trade a turn for tokens.** Only a skill's name and description sit in
  the system prompt; the body arrives by `read_file`. Turn 2 of every loop above
  is that overhead — one extra round trip, bought in exchange for not carrying
  four full procedures in context for the whole run. Each agent loads two, so
  the trade pays.
- **`docs.max_read_pages` is a loop-shape control, not just a truncation guard.**
  When `read_document` truncates it tells the model where to resume, turning one
  enormous turn into several bounded ones. Lower it and analysts take more,
  smaller turns; raise it and they take fewer, fatter ones that crowd the
  context. Worth tuning if analysts run out of room before their last question.

---

## 5. The skills library

Four skills, each a folder with one `SKILL.md`. They hold the *procedural*
knowledge that used to bloat the prompts: long, referenced occasionally, and
shared between agents that otherwise have nothing in common. **A skill lives
with the agent that uses it**, and moves to `shared/skills/` only when a second
agent package needs it.

| Skill | Granted to | Lives in | What it holds |
|---|---|---|---|
| `evidence-citations` | `writer`, `doc-analyst` | `shared/skills/` | The `<doc> p.<n>` format; never cite a page you have not read; the `UNVERIFIED:` prefix; a table separating silence from disagreement; what an extraction failure means. |
| `document-triage` | `comparer`, `doc-analyst` | `agents/comparer/skills/` | Establish issuer / date / status / scope from the front matter; search to locate then read to understand; the vocabulary problem (synonym, actor, obligation verb, heading); budget and what to record as skipped. |
| `handoff-notes` | `comparer` | `agents/comparer/skills/` | Writing for a reader with no memory of you; the four required sections (open disputes, off-topic, extraction gaps, watch out for) and what makes each actionable. |
| `comparison-report` | `writer` | `agents/writer/skills/` | Settle the disputes before writing; the six report sections; how to build the at-a-glance table; what belongs under Limits. |

`evidence-citations` is the only one in `shared/`, and only because it crosses
two agent packages: the `writer` and the `comparer`'s `doc-analyst`.
`document-triage` is used by the `comparer` and by its *own* subagent, which is
still one owner, so it stays in that agent's folder.

The grants overlap without being identical, which is the point: the writer needs
citation rules and report structure, the analyst needs citation rules and triage,
the comparer needs triage and handoff discipline. Each sees only its own list.

Each file is frontmatter (`name` matching the folder, `description` written as
*when to read this*, since the description is all the model sees until it opens
the file) followed by Markdown instructions.

**To add one:** create `agents/<agent>/skills/<name>/SKILL.md` with matching
frontmatter, then add `<name>` to that agent's `agent.yaml` or a subagent's
`subagent.yaml`. `load_library()` picks it up from that root, `_normalize()`
validates the reference, and `skill_files()` mounts it. Defining the same name
in two roots is a hard error naming both.

---

## 6. How to extend it

| You want to | Do this |
|---|---|
| Change how a stage behaves | Edit `agents/<role>/prompt.md`. |
| Add a procedure an agent consults | Add `agents/<role>/skills/<name>/SKILL.md`, name it in that agent's `agent.yaml`. |
| Give one agent a private tool | Write a `@tool` in `agents/<role>/tools.py` and append it to `TOOLS`. The file is already there and already empty. |
| Give one agent private middleware | Same, in `agents/<role>/middleware.py`. |
| Add a subagent | A directory under `agents/<role>/subagents/` — `subagent.yaml`, `prompt.md`, `tools.py`, `skills/` — plus its directory name in the parent's `subagents:` list. It appears on that agent's `task` tool automatically. |
| Add a stage | A directory under `agents/` with the eight entries, one line in `agents/registry.py`, then a node, an edge and its name in `STAGES` in `graph.py`. |
| Give a stage a review gate | Add `GATES[<role>] = "review_<x>"` in `graph.py` plus three lines in `build_flow`: `add_node(gate_node(...))`, the edge in, and `add_conditional_edges(..., gate_route(...))`. What is shown and what is editable come off the config. |
| Change what a stage is told on a revision | Edit `review.revision_prompt` in `config.yaml`. |
| Turn the gates off | `review.enabled: false`. The nodes stay wired and become no-ops. |
| Use a different model for one stage | Add a `model:` block to that agent's `agent.yaml`; it merges over the top-level one. |
| Switch provider | One key: `model.provider`, or `MODEL_PROVIDER` in `.env`. |
| Turn on tracing | `LANGSMITH_ENABLED=true` and `LANGSMITH_API_KEY` in `.env`. No code change. |

Most of those stay inside one agent's directory, which is the point of the
layout. Only two reach the orchestration layer — adding a stage and adding a
gate, both `graph.py` plus one line in `registry.py`. The other reasons to open
the rest of the package are a new graph shape (a branch, a loop, a fan-out —
also `graph.py`), a new document format alongside PDFs
(`shared/tools/corpus.py`), a third provider (`harness/model.py`), or a
different way of watching a run (`io/renderer.py`).
