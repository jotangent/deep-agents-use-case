# Architecture

Every file in this project: what it is for, what is in it, and why it works the
way it does. `README.md` is the short version for someone who wants to run it;
this is the long version for someone who wants to change it.

---

## 1. The shape of the thing

The project reads a folder of related PDFs and writes one comparison report. It
does that with **two deep agents running as nodes of a LangGraph `StateGraph`**,
handing work to each other through a **scratchpad of files** rather than a
shared conversation.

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
    stage_writer["<b>writer</b><br/>writes /COMPARISON.md"]
    stage_comparer -- "/survey.md, /questions.md, /notes/*,<br/>/handoff.md" --> stage_writer
    skills_writer[/"skills<br/>• comparison-report<br/>• evidence-citations"/]
    skills_writer -.-> stage_writer
    END_(["END"])
    stage_writer --> END_

    classDef builtin fill:#eef2f7,stroke:#64748b,stroke-width:1px;
    classDef stage fill:#e8f0fe,stroke:#1a73e8,stroke-width:2px;
    classDef sub fill:#fff4e5,stroke:#f59e0b,stroke-width:1px;
    classDef skill fill:#f3e8ff,stroke:#9333ea,stroke-width:1px;
    class ingest builtin;
    class stage_comparer,stage_writer stage;
    class sub_comparer_doc_analyst sub;
    class skills_comparer,skills_writer skill;
```

That diagram is generated from `agent_config.yaml` — `python mermaid.py` for the
Mermaid source above, `python mermaid.py --png` for a picture. It is not
maintained by hand, so it cannot drift from the config the run actually reads.

### The one idea worth understanding

**Behaviour is data; mechanism is code.** Four things are declared in
`agent_config.yaml` and in `skills/`, and none of them is named in the code that
builds and runs the graph:

| Declared | Where | The package's role |
|---|---|---|
| Which stages exist and in what order | `flow:` | builds a node per entry |
| What each stage is told to do | `agents.<role>.system_prompt` | passes it through |
| Which files cross each stage boundary | `reads` / `writes` globs | filters by them |
| Which procedures each agent can consult | `skills:` + `skills/` | mounts them |

Adding a third stage, granting a skill to a subagent, or changing the report's
shape is an edit to YAML or Markdown. `doc_comparer/flow.py` contains no string
`"comparer"` and no string `"writer"`.

### Three layers

```
                interfaces      main.py        app.py        mermaid.py
                                    \            |            /
                behaviour        agent_config.yaml  +  skills/*/SKILL.md
                                    \            |            /
                mechanism             doc_comparer/  (7 modules)
```

---

## 2. Root files

### `agent_config.yaml` — 260 lines, all of the behaviour

The single source of truth for what the agents do. Loaded by `config.py`, which
substitutes `${VAR}` and `${VAR:-default}` from the environment before parsing
the result.

Sections, in file order:

| Key | Contents |
|---|---|
| `model` | `provider` (`databricks` \| `azure_openai`) plus one block per provider — a Databricks serving-endpoint name, or an Azure deployment/api-version/model. |
| `docs` | Corpus limits: `max_page_chars` (4000), `max_read_pages` (25 per `read_document` call), `max_results` (60 per search). |
| `run` | `recursion_limit` (200 — LangGraph's default of 25 is far too low here), `show_thinking`, `truncate`. |
| `langsmith` | `enabled` and `project`. Off by default. |
| `flow` | `[comparer, writer]` — the stages of the parent graph, in order. `ingest` is implicit and always first. |
| `agents` | One entry per stage. Each has `reads`, `writes`, `subagents`, `skills`, `system_prompt`, `task_prompt`, optionally `report` and a `model` override. |
| `subagents` | A shared pool. Each has `name`, `description`, `system_prompt`, `skills`. Agents draw from it by name. |
| `question` | The run's ask, shown to every stage under `## This run`. |

Two conventions carry most of the design:

- **`reads` / `writes` are the stage contract.** A stage is invoked with only the
  scratchpad files its `reads` globs select, and only the files its `writes`
  globs claim are handed onward. The `comparer`'s `writes` deliberately excludes
  `/COMPARISON.md`: the prompt split ("you do not write the report") is only real
  because the contract enforces it.
- **A per-agent `model:` block merges over the top-level one**, so a stage names
  only the keys it wants to change — e.g. a cheap model for surveying and an
  expensive one for writing.

**Deliberately absent:** `temperature` and `max_tokens`. Reasoning models reject
an explicit temperature on both providers, and an endpoint or deployment name
does not reveal which kind you have. Both are left at the model's own defaults;
pin them in `doc_comparer/agent.py` if you ever need to.

### `main.py` — 90 lines, the terminal interface

```bash
python main.py
```

`ask_for_corpus()` loops on `input()` until it gets a folder that yields a
readable `Corpus`, treating blank input, EOF and Ctrl-C as "leaving". `main()`
then loads the config, prints a banner (document count, provider, the flow's
stage names, tracing status, the corpus listing), builds the flow, streams it
through a `Renderer`, and writes `COMPARISON.md` next to itself.

The report is pulled out of the **final parent state**, not off disk and not out
of any agent's return value — `final["files"]["/COMPARISON.md"]`. If that key is
missing the exit is non-zero and the error names every path the scratchpad *did*
hold, which is the difference between a debuggable failure and a silent one.

Exit codes: `0` success or user quit, `1` run failed or no report, `2` config
error, `130` Ctrl-C.

### `app.py` — 328 lines, the Streamlit interface

```bash
streamlit run app.py
```

Same config, same package, same flow as `main.py`. The only thing that differs
is where the run is watched.

- **`LiveView(Renderer)`** — the interesting part. `Renderer` already prints to
  any file-like `out`, so `LiveView` *is* that sink: its `write()` accumulates
  bytes into lines and keeps only the last `tail` (60). The live view is
  therefore the terminal renderer reused verbatim, not a second implementation.
  It repaints three fixed slots — stage breadcrumb, plan, activity log —
  throttled to 5 Hz, because a fast run emits lines quicker than the browser can
  usefully repaint and painting per line makes the whole run crawl. `Renderer` is
  constructed with `show_plan=False` so the plan is repainted in place instead of
  a fresh PLAN box being appended on every change.
- **`stage_labels(cfg)`** derives the breadcrumb from `stage_names(cfg)`, so a
  stage added to the YAML appears in the UI with no edit here.
- **`corpus_from_uploads()`** materialises uploaded PDFs into a temp folder,
  because `Corpus` reads a folder rather than bytes. Uploads are what a hosted
  deployment needs — there is no user filesystem to point at.
- **`extract_report()`** returns `(text, all_paths)` so a missing report can say
  what the agent wrote instead.

Page layout: a sidebar showing the resolved model, run controls, tracing status
and the flow (stages, their subagents, their skills — read straight off the
config); then Documents → Question → Run; then the finished report with a
download button, with the plan, stage notes and full activity log in expanders.
The whole live area sits inside one `st.empty()` so it can be cleared in a single
call when the run ends — the report should be what you land on, not a transcript
you scroll past.

### `mermaid.py` — 224 lines, the diagram generator

```bash
python mermaid.py --png                  # write flow.png
python mermaid.py                        # write flow.mmd (source) and print it
python mermaid.py --svg                  # write flow.svg
python mermaid.py --stdout               # print the source only
python mermaid.py --png -o docs/arch.png -c other_config.yaml
```

Reads `agent_config.yaml` through the same `load_config()` the run uses and
emits Mermaid `flowchart TD` source: START → ingest → each stage in `flow:` →
END, with each stage's `writes` in its box, its `reads` on the incoming edge,
its subagents as dotted `task` round-trips, and its skills as an attached
parallelogram.

No model, no provider credentials, no PDFs, no compiled graph — which is what
makes it usable as a documentation step in CI. `_esc()` escapes the characters
that break Mermaid's label parser (quotes, brackets, backslashes) and `_lines()`
wraps long glob lists into `<br/>`-separated lines so a label stays a readable
box.

`render_image()` shells out to **mermaid-cli**, which is a Node tool: it prefers
a globally installed `mmdc` and falls back to `npx -y @mermaid-js/mermaid-cli`,
which downloads once and caches. That fallback is why `.mmd` and not `.png` is
the default output — nothing else in this project needs Node, and the source
form renders anywhere Mermaid does (mermaid.live, a ` ```mermaid ` fence on
GitHub, a VS Code preview extension). Missing Node produces an explanation and
exit 1, not a traceback. Defaults worth knowing: `--scale 3`, because 1x is a
blurry thumbnail once the flow has more than a couple of stages, and a white
background, because a transparent PNG with dark text vanishes against a dark
document. The source is written to a temp file for the render, so asking for a
PNG does not silently leave a `flow.mmd` behind.

It deliberately does *not* draw the inside of a deep agent (its plan/act loop,
its filesystem tools) — that is deepagents' business and identical for every
stage. LangGraph's own node-level rendering, `flow.get_graph().draw_mermaid()`,
needs a `Corpus` and therefore PDFs before it can build the graph at all.

### `flow.mmd` / `flow.png` / `flow.svg`

Generated output of `mermaid.py` — the Mermaid source and the rendered pictures.
Regenerate after editing the YAML. `flow.mmd` is the diagram embedded at the top
of this file.

### `conftest.py` — 2 lines

A comment and nothing else. Its existence is the point: pytest adds the
directory containing the root `conftest.py` to `sys.path`, which is how
`tests/test_*.py` can `import doc_comparer` without the project being installed.

### `pyproject.toml` / `requirements.txt` / `uv.lock`

`pyproject.toml` declares the package metadata and dependencies for `uv` /
`pip install -e .`; `uv.lock` is the resolved lockfile. `requirements.txt` is the
same dependency set annotated with *why* each entry is there and which ones are
optional — both provider integrations are listed, and you only need the one your
`MODEL_PROVIDER` names. Python ≥ 3.11. Pinned against deepagents 0.7.8,
langchain 1.3, langgraph 1.2.

### `.env` / `.env.example`

`.env.example` is the committed template; `.env` is the real one and is
gitignored. Every variable in the example is one `agent_config.yaml` actually
substitutes: `MODEL_PROVIDER`, the Databricks host/token/endpoint, the four
Azure OpenAI values, and the three LangSmith ones. `load_config()` calls
`load_dotenv(..., override=False)`, so nothing needs exporting and anything
already exported in your shell wins over the file.

### `.gitignore`

Ignores secrets (`.env`, `.env.*` except the example, `.streamlit/secrets.toml`),
virtualenvs, Python and tool caches, the generated `COMPARISON.md`, and the
document corpora (`sample_docs/`, `docs/`) — PDFs are inputs, often large and
often not yours to redistribute.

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

## 3. `doc_comparer/` — the package

Seven modules, ~910 lines. No module here names a stage, a skill or a prompt —
with one deliberate exception, `config.py`'s backwards-compatible lift, which
knows the role name it turns a pre-graph config into.

```
config.py    ── loads and validates agent_config.yaml
corpus.py    ── PDFs → pages in memory → three read-only tools
skills.py    ── skills/*/SKILL.md → per-agent scratchpad mounts
agent.py     ── model, tracing, build one deep agent, stream any graph
flow.py      ── the parent StateGraph and its stage contract
renderer.py  ── the live view of plans, tools and delegations
__init__.py  ── the public surface
```

### `__init__.py` — 30 lines

A module map in the docstring and a flat re-export of the public names, so both
interfaces import from `doc_comparer` rather than reaching into submodules.
Exports `load_config`, `Corpus`, `make_doc_tools`, `Renderer`, `Skill`,
`load_library`, `mount`, `resolve`, `build_agent`, `run`, `stream`,
`setup_langsmith`, `skill_files`, `FlowState`, `build_flow`, `file_merge`,
`run_flow`, `select`, `stage_names`.

### `config.py` — 118 lines

**Purpose:** turn `agent_config.yaml` into a validated dict, and fail loudly at
load time rather than minutes into a paid run.

- `CONFIG_PATH` / `ENV_PATH` — the YAML and the `.env` next to it.
- `load_config(path, skills_dir)` — calls `load_dotenv` first so credentials are
  in `os.environ` before substitution, then walks the parsed YAML recursively
  substituting `${VAR}` and `${VAR:-default}` via the `_ENV` regex, then checks
  the required top-level keys, then normalises the LangSmith `enabled` flag from
  any of `1/true/yes/on`, and finally hands off to `_normalize()` with the skill
  library loaded from `skills_dir`.
- `_normalize(cfg, library)` — the validation and defaulting pass. It:
  1. **Lifts the old single-agent shape.** A config from before the graph had one
     top-level `system_prompt` and a flat `subagents:` list; that is one agent
     doing every phase, so it becomes a single `comparer` with an empty
     scratchpad and permissive `writes`. Configs that already have `agents:` are
     untouched.
  2. Defaults `skills` on every subagent and resolves the names against the
     library.
  3. For each agent: requires `system_prompt` and `task_prompt`; defaults
     `reads` (`[]`), `writes` (`["/*"]`), `subagents` (`[]`), `skills` (`[]`);
     merges the per-agent `model` override over the top-level block; checks every
     named subagent is in the pool; resolves every named skill.
  4. Defaults `flow` to every agent in declaration order and checks each entry is
     a defined agent.

Three classes of typo are therefore caught before a provider is ever contacted:
an unknown subagent, an unknown skill, an unknown stage.

### `corpus.py` — 156 lines

**Purpose:** a folder of PDFs as pages in memory, and the three read-only tools
that expose them. Pure — no model, no network — which is why most of the test
suite can exercise it directly.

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

### `skills.py` — 163 lines

**Purpose:** the skills library, and the mount that makes a skill visible to
exactly one agent.

A skill is a folder holding a `SKILL.md` with YAML frontmatter (`name`,
`description`) plus any supporting files. deepagents' `SkillsMiddleware` puts
each skill's *name and description* in the system prompt and lets the agent
`read_file` the body only when it decides the skill applies — **progressive
disclosure**, so a 100-line procedure costs two lines of context until it is
needed.

- `SKILLS_DIR`, `MOUNT` (`/skills`), `MAX_SUPPORT_BYTES` (64 KB),
  `SUPPORT_SUFFIXES` — supporting files are mounted alongside `SKILL.md` so a
  skill can ship a checklist or template; anything binary or larger is skipped,
  because skills are instructions, not data.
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
    skipped as *"no valid YAML frontmatter found"*. A test guards this.
- `load_library(folder)` → `{name: Skill}`. A missing folder returns `{}`, not an
  error: a project with no skills yet is a valid project.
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
  sees the other's list. A test asserts exactly that in both directions.
- `source_path(owner)` → `/skills/<owner>/`, the value passed as deepagents'
  `skills=` source.
- `is_mounted(path)` → whether a scratchpad path is a mounted skill. Used by
  `flow.py` to keep the mount out of the checkpoint and by `renderer.py` to keep
  it out of the activity log — it is an *input* to a stage, not the agent's work.

Adding a skill is a folder plus a name in the YAML. No code.

### `agent.py` — 173 lines

**Purpose:** build one deep agent by role, and stream any graph.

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
  must not leak into it. Parametrised tests cover all five cases.
- `setup_langsmith(cfg)` — sets `LANGSMITH_TRACING` / `LANGSMITH_PROJECT` and
  returns a one-line status for the banner. Nothing in the package imports
  langsmith or passes callbacks: LangChain auto-instruments from environment
  variables, so turning tracing on is a config change, not a code change.
  Enabled without a key degrades to off and says so, rather than dying. The
  docstring carries the warning that trace payloads include tool outputs — here,
  document text.
- `skill_files(cfg, role, library)` — the mount for a role **and every subagent
  it can spawn**, because a subagent inherits the parent's state and cannot mount
  anything itself. Whoever builds the parent must mount the children's skills.
- `build_agent(cfg, corpus, model, role, library)` — assembles one
  `create_deep_agent`:
  - `model` is injectable so tests need no provider.
  - `tools=make_doc_tools(corpus)`.
  - `system_prompt` = a generated `# This run` corpus header + the role's
    `system_prompt`.
  - `subagents` — each pool spec copied, with its `skills:` *list of names*
    swapped for the one *source path* that holds them, which is the shape
    deepagents' `SubAgent` spec expects. Subagents get **no `tools` key** on
    purpose: omitting it makes them inherit the parent's tools, including the
    scratchpad they need to write notes to.
  - `skills=[source_path(role)]` — or `None` when the role has none, because an
    empty source list still prints a Skills System block telling the model to go
    create some.
  - `middleware=[TodoListMiddleware()]` — **`write_todos` is opt-in** in
    deepagents 0.7.x. A bare `create_deep_agent()` gives you the filesystem tools
    and `task` but *not* `write_todos`, and without it there is no plan to
    render. A test guards against it being dropped.
  - **No checkpointer** — it belongs on the parent flow, which each agent
    inherits as a subgraph. Passing one to both opens a second namespace.
- `stream(graph, inputs, cfg, renderer)` — streams with
  `stream_mode=["updates", "values"]` and **`subgraphs=True`**, which is what
  makes a staged agent's work visible: events from inside a node-invoked agent
  surface with a namespace, which the renderer turns into a stage banner and an
  indent. Returns the last top-level `values` payload as the final state.
- `run(agent, question, cfg, renderer, files)` — streams one bare agent without
  the flow around it. `files` seeds the scratchpad; pass `skill_files(cfg, role)`
  here or the agent's skills will not be in its prompt.

### `flow.py` — 148 lines

**Purpose:** the parent graph. `ingest` is built in — it is the one node that is
mechanism rather than behaviour — and everything after it comes from `flow:`.

- `file_merge(left, right)` — the reducer on the `files` channel. Merges one
  stage's writes into the scratchpad and **treats a `None` value as a delete**,
  matching deepagents' own delta semantics. A plain dict channel would let each
  stage clobber the last one's work; storing the `None` would hand the next stage
  a broken entry. Five tests cover it.
- `class FlowState(TypedDict)` — what crosses a stage boundary and nothing more:
  `question`, `folder`, `files` (reduced by `file_merge`), `stage_notes` (reduced
  by `operator.add`), `report`. **The `Corpus` is deliberately absent**: it is
  megabytes of extracted PDF text and would land in every checkpoint. Only
  `folder` is kept, which is enough to rebuild it deterministically with no model
  and no network.
- `select(files, globs)` — the files matching any glob, via `fnmatch`. This one
  function *is* the stage contract.
- `ingest_node(corpus)` — records the folder and each document's page count into
  `stage_notes`. The text itself stays in the closure, never in state.
- `deep_node(role, cfg, corpus, model, library)` — one deep agent as a graph
  node. It builds the agent, invokes it with a **fresh message list** (task
  prompt + `## This run` + the question), its mounted skills, and the files its
  `reads` globs select; then returns only the files its `writes` globs claim,
  with mounted skill paths stripped even if a permissive glob would match them.
  If the agent declares `report:`, that file's content is also lifted into
  `state["report"]`.
- `stage_names(cfg)` → `["ingest", *cfg["flow"]]` — every node in order, which is
  what a front end labels.
- `build_flow(cfg, corpus, models, checkpointer, library)` — adds `ingest`, then
  one node per `flow:` entry chained in order, then `END`. Compiles with a
  `MemorySaver` unless one is passed. The checkpointer goes on the parent
  **only**. `models` maps a role to an instance so tests need no provider;
  `library` is injectable so a test can mount from a temp folder.
- `run_flow(flow, question, cfg, renderer)` — seeds `{question, files, stage_notes}`
  and streams.

**Why the scratchpad rather than the message list.** Each stage starts from an
empty conversation. That keeps every stage's context small, makes the handoff
explicit and inspectable, and gives the checkpointer something small to store. It
is also exactly what deepagents already does for its own subagents — the graph
applies the same idea one level up.

**Why the boundary is checkpointed.** The compare stage reads the PDFs and
delegates to one analyst per document; that is the expensive part of the run. If
the write stage dies, resuming the same `thread_id` with `invoke(None, config)`
picks up after `compare` without re-reading a single PDF. There is a test that
kills the writer, asserts the comparer's `/handoff.md` survived in the
checkpoint, resumes with a working writer, and asserts the comparer did not run
again.

The graph is linear on purpose. A stage that should fan out or loop is a branch
to add here — but node building, the reads/writes contract and skill mounting are
already per-role, so adding one is an edge, not a rewrite.

### `renderer.py` — 122 lines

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
  `sys.stdout` would capture the original stream and ignore later redirection,
  which is exactly what breaks under pytest's `capsys`.
- `summary()` — `N tool calls, N delegations, N scratchpad files, N tool errors`.

---

## 4. `skills/` — the library

Four skills, each a folder with one `SKILL.md`. They hold the *procedural*
knowledge that used to bloat the prompts: long, referenced occasionally, and
shared between agents that otherwise have nothing in common.

| Skill | Granted to | What it holds |
|---|---|---|
| `evidence-citations` | `writer`, `doc-analyst` | The `<doc> p.<n>` format; never cite a page you have not read; the `UNVERIFIED:` prefix; a table separating silence from disagreement; what an extraction failure means. |
| `document-triage` | `comparer`, `doc-analyst` | Establish issuer / date / status / scope from the front matter; search to locate then read to understand; the vocabulary problem (synonym, actor, obligation verb, heading); budget and what to record as skipped. |
| `handoff-notes` | `comparer` | Writing for a reader with no memory of you; the four required sections (open disputes, off-topic, extraction gaps, watch out for) and what makes each actionable. |
| `comparison-report` | `writer` | Settle the disputes before writing; the six report sections; how to build the at-a-glance table; what belongs under Limits. |

The grants overlap without being identical, which is the point: the writer needs
citation rules and report structure, the analyst needs citation rules and triage,
the comparer needs triage and handoff discipline. Each sees only its own list.

Each file is frontmatter (`name` matching the folder, `description` written as
*when to read this*, since the description is all the model sees until it opens
the file) followed by Markdown instructions.

**To add one:** create `skills/<name>/SKILL.md` with matching frontmatter, then
add `<name>` to an agent's or subagent's `skills:` list. `load_library()` picks
it up, `_normalize()` validates the reference, `skill_files()` mounts it, and
`mermaid.py` draws it.

---

## 5. `tests/` — 68 tests, no model, no workspace, no network

Every test runs against a scripted model. Nothing here contacts Databricks,
Azure or LangSmith.

### `tests/test_compare.py` — 268 lines

The shared fixtures and the single-agent tests.

- **`class Scripted(BaseChatModel)`** — replays a fixed list of `AIMessage`s,
  ignoring its input. `bind_tools` returns `self`. Both other test modules import
  it. `call(name, args, id)` builds a tool-call message.
- The `corpus` fixture reads PDFs from a `docs/` folder next to `main.py` and
  **skips** if it is empty, so a fresh clone still runs green — 13 skips is the
  expected result without one.
- Config: the shipped YAML parses, both providers are configured, a bad provider
  is rejected, `${VAR}` and `${VAR:-default}` substitution works both ways.
- Corpus: page counts in the listing, `p.N` citation markers, truncation
  including the `start_page=` to continue at and the `UNVERIFIED` warning,
  reading past the end, search returning doc+page, scoping search to one
  document, the "try synonyms" message on no match, name resolution being
  forgiving, an empty folder reported not crashed, and tools returning `ERROR:`
  text rather than raising.
- Graph: `write_todos` and `task` are installed and `doc-analyst` is on the task
  tool (this is the guard against `TodoListMiddleware` being dropped); one
  end-to-end run of the **real** graph — real deepagents middleware, real
  LangGraph, real tools — including a bad document name surfacing as an error
  line instead of killing the run; and `show_thinking: false` actually silencing
  the renderer.
- Azure: five parametrised `_azure_model_name` cases, and a check that neither
  `temperature` nor `max_tokens`/`max_completion_tokens` reaches the request body.

### `tests/test_flow.py` — 360 lines

The graph.

- The reducer: disjoint merges, same-path overwrite, `None` as delete, no
  mutation of its input, empty sides; and `select` matching globs.
- Config: both stages present, the comparer's `writes` genuinely excluding
  `/COMPARISON.md`, the writer keeping source access, the old single-agent lift,
  per-agent model override falling back to the top level, unknown subagent
  rejected.
- The flow is the config: `stage_names`, `flow` defaulting to declaration order,
  an undefined stage rejected, and **`test_adding_a_stage_is_a_config_change_only`**
  — a third `reviewer` stage added purely in a dict, run end to end, asserting
  the node ran in order and its `report` was lifted. That test is the claim this
  package makes about being reusable.
- Behaviour: the report landing in parent state; ingest recording page counts but
  never the text; the comparer's uncontracted `/scratch.md` not crossing the
  boundary; the writer receiving exactly its `reads` and a fresh message list;
  and **the resume test** described under `flow.py` above.
- The renderer banners each stage and keeps the indent right now that the
  namespace has an extra level.

### `tests/test_skills.py` — 289 lines

The skills layer.

- The library: the four shipped skills load with names matching folders;
  `SKILL.md` is mounted **with its frontmatter** (the failure this guards against
  is silent); a missing folder is not an error; supporting text files are mounted
  and binaries are not; frontmatter errors (name mismatch, missing description,
  bad name shape, no frontmatter at all) are rejected with the file named;
  `resolve` names the alternatives.
- The mount: namespacing by owner, the `FileData` shape the state backend reads,
  `source_path`, `skill_files` covering the role's subagents, and an agent with
  no skills mounting nothing.
- Config-time validation: the shipped config only names skills that exist; an
  unknown skill on an agent or on a subagent is rejected at load; skills default
  to empty; `load_config(path, skills_dir)` reads from a given folder — which is
  also how a project reusing this pattern relocates `skills/`.
- **What the model actually sees**, by capturing the system prompt of a real
  agent build: granted skills reach the prompt with a readable path; a subagent's
  skills are not the parent's and vice versa; the mount never crosses a stage
  boundary or appears in the activity log; and an agent with no skills gets no
  Skills System block at all.

### What the tests cannot cover

Whether an endpoint responds, whether the configured endpoint or deployment
exists, whether a real model frames good questions or writes a good comparison,
and how long a run takes on full-size documents. Those need your workspace.

---

## 6. How to extend it

| You want to | Do this |
|---|---|
| Change how a stage behaves | Edit its `system_prompt` in `agent_config.yaml`. |
| Add a procedure an agent consults | Add `skills/<name>/SKILL.md`, name it in that agent's `skills:`. |
| Add a subagent | Append to the `subagents:` pool, name it in an agent's `subagents:`. It appears on that agent's `task` tool automatically. |
| Add a stage | Add an entry to `agents:` with its `reads`/`writes` globs, add its name to `flow:`. |
| Use a different model for one stage | Add a `model:` block to that agent; it merges over the top-level one. |
| Switch provider | One key: `model.provider`, or `MODEL_PROVIDER` in `.env`. |
| Turn on tracing | `LANGSMITH_ENABLED=true` and `LANGSMITH_API_KEY` in `.env`. No code change. |
| Redraw the diagram | `python mermaid.py --png` (or plain, for Mermaid source). |

None of those touch Python. The only reasons to open `doc_comparer/` are a new
graph shape (a branch, a loop, a fan-out in `flow.py`), a new document format
alongside PDFs (`corpus.py`), a third provider (`agent.py`), or a different way
of watching a run (`renderer.py`).
