# Simplify doc_comparer: 7 modules, one build_agent, example tools

This is a working, tested app that got structured for a system ten times its
size. Cut it back. The target is **~650 lines of package code across 7 modules**,
down from 1,753 across 27 files — with every feature intact.

Read `ARCHITECTURE.md` and `README.md` first: they are accurate about why things
are the way they are. You are removing scaffolding, not re-deciding behaviour.

**The bar for every decision:** adding an agent, a tool, or a skill should be
obvious from looking at the tree. Prefer a dict over a dataclass, a function over
a class, one convention over a special case, an explicit import over a lookup.
Do not add an abstraction that has no second user.

Work in the phases in §10 and run `pytest -q` after each. Use `git mv` so history
follows files.

---

## 1. Target tree

```
repo/
├── app.py                    streamlit — the ONLY entrypoint
├── draw.py                   standalone: python draw.py
├── config.yaml  pyproject.toml  flow.png  .env  .env.example
├── src/doc_comparer/
│   ├── __init__.py           trimmed re-exports
│   ├── config.py             paths, load config.yaml + agent dirs, tracing
│   ├── corpus.py             PDFs + list/read/search tools
│   ├── skills.py             read + mount, PER OWNER
│   ├── model.py              databricks | azure_openai
│   ├── agent.py              AGENTS table + build_agent()
│   ├── graph.py              FlowState, file_merge, select, nodes, gates,
│   │                         build_flow, run_flow, stream, run
│   ├── renderer.py
│   └── agents/
│       ├── comparer/
│       │   ├── __init__.py         one-line docstring
│       │   ├── agent.yaml          model, reads/writes, skills, task, subagents
│       │   ├── prompt.md
│       │   ├── tools.py            make_tools() → document_outline
│       │   ├── skills/document-triage/SKILL.md
│       │   ├── skills/handoff-notes/SKILL.md
│       │   └── subagents/doc_analyst/
│       │       ├── __init__.py     one-line docstring
│       │       ├── subagent.yaml  prompt.md  tools.py
│       │       └── skills/evidence-citations/SKILL.md
│       └── writer/
│           ├── __init__.py  agent.yaml  prompt.md
│           ├── tools.py            make_tools() → verify_quote
│           └── skills/comparison-report/SKILL.md
│           └── skills/evidence-citations/SKILL.md
└── tests/                    flat: test_config, test_corpus, test_skills,
                              test_agents, test_graph, helpers
```

## 2. Delete

| Path | Why |
|---|---|
| `apps/cli.py` and the `apps/` directory | Streamlit is the only front end now |
| `agents/comparer/middleware.py`, `agents/writer/middleware.py` | always empty |
| `agents/registry.py` | the table moves into `agent.py` |
| `agents/__init__.py` | `skill_files` moves to `skills.py`; nothing else in it |
| `paths.py` | four constants → `config.py` |
| `state.py` | → `graph.py` |
| `core/stream.py` | → `graph.py` |
| `core/tracing.py` | → `config.py` |
| `core/__init__.py`, `shared/__init__.py`, `shared/tools/__init__.py`, `io/__init__.py` | directories go away |
| `agents/comparer/task.md`, `agents/writer/task.md` | → `task:` in each `agent.yaml` |
| `shared/skills/` | see §6 |

Do **not** create `spec.py`, `studio.py`, `registry.py`, or any per-agent
`build()`. Delete `studio_flow`/`studio_build`/`studio_inputs` wherever they
exist. Keep `langgraph.json`, pointing `flow` at a three-line zero-arg wrapper
in `graph.py` that reads `DOC_FOLDER`; drop the per-agent Studio graphs.

## 3. Move

| From | To |
|---|---|
| `core/model.py` | `doc_comparer/model.py` |
| `core/skills.py` | `doc_comparer/skills.py` (rewritten — §6) |
| `shared/tools/corpus.py` | `doc_comparer/corpus.py` |
| `io/renderer.py` | `doc_comparer/renderer.py` |
| `io/mermaid.py` | `draw.py` at the **repo root** (§8) |

## 4. `agent.py` — the one `create_deep_agent`

Both `agents/*/__init__.py` currently hold near-identical `build()` functions.
Delete both and write one, parameterised by role. The per-agent Python table
goes at the top of the same file, next to the only function that reads it.

```python
"""Assembling a deep agent from its directory — the one create_deep_agent call.

Everything that differs between agents arrives as data: prompts, globs, skills
and the model override from the merged config; tools from the table below.
"""

from __future__ import annotations

from .agents.comparer import tools as comparer_tools
from .agents.comparer.subagents.doc_analyst import tools as doc_analyst_tools
from .agents.writer import tools as writer_tools
from .config import AGENTS_DIR
from .corpus import make_doc_tools
from .model import make_model
from .skills import skill_files, source_path

# What each agent is made of, in Python. Everything else about an agent lives in
# its own directory. Adding an agent: a directory under agents/, an entry here,
# and a node and an edge in graph.py.
AGENTS = {
    "comparer": {
        "tools": comparer_tools.make_tools,
        # Keyed by the name deepagents delegates to, not the directory name.
        "subagent_tools": {"doc-analyst": doc_analyst_tools.make_tools},
    },
    "writer": {
        "tools": writer_tools.make_tools,
        "subagent_tools": {},
    },
}


def build_agent(role, cfg, corpus, *, model=None):
    """Assemble one deep agent by role. Returns a compiled graph."""
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware

    a, spec = cfg["agents"][role], AGENTS[role]

    subagents = []
    for sub in a["subagents"]:
        s = dict(sub)
        if s.pop("skills", None):
            s["skills"] = [source_path(s["name"])]
        # Only when non-empty. `tools: []` would strip the inherited scratchpad
        # tools rather than add nothing.
        make = spec["subagent_tools"].get(s["name"])
        if make and (tools := make(corpus)):
            s["tools"] = tools
        subagents.append(s)

    header = ("# This run\nCorpus:\n" +
              "\n".join(f"  - {n} ({len(p)} pages)"
                        for n, p in corpus.docs.items()) + "\n\n")

    # TodoListMiddleware supplies write_todos — it is OPT-IN in deepagents 0.7.x.
    # No checkpointer here: the parent flow owns it and each agent inherits it as
    # a subgraph.
    return create_deep_agent(
        model=model or make_model(a["model"]),
        tools=[*make_doc_tools(corpus), *spec["tools"](corpus)],
        system_prompt=header + a["system_prompt"],
        subagents=subagents,
        skills=[source_path(role)] if a.get("skills") else None,
        middleware=[TodoListMiddleware()],
        name=role,
    )
```

There is no `middleware` key. If an agent ever needs its own, add one to the
table then — not now.

`agents/<name>/__init__.py` and `subagents/doc_analyst/__init__.py` keep a
one-line docstring and **no imports and no code**. They exist so `tools.py` is
importable.

## 5. One tool convention: `make_tools(corpus)`

Every `tools.py` — agents and subagents alike — exports exactly this:

```python
def make_tools(corpus) -> list:
    """This agent's own tools. Ignore `corpus` if you don't need it."""
    return []
```

A factory, not a `TOOLS = []` list: a static list can never hold a tool that
needs the corpus, and both example tools below do. `build_agent` calls it.

Put this comment in every `tools.py`, because it is what people get wrong:

```python
# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over the
# corpus.
```

### 5a. `agents/comparer/tools.py`

```python
"""Tools private to the comparer.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over the
# corpus.
"""

from __future__ import annotations

import re

from langchain_core.tools import tool

# A heading: a short line, no terminal sentence punctuation, often numbered.
_HEADING = re.compile(r"^\s*(\d+(\.\d+)*\.?\s+)?[A-Z][^.!?]{3,70}\s*$")


def make_tools(corpus) -> list:
    @tool
    def document_outline(name: str, pages: int = 12) -> str:
        """Candidate headings from the front of a document, so you can see what
        it covers without reading it. Use this in the SURVEY step, before
        read_document — it is far cheaper. Returns `p.<n>: <heading>` lines."""
        try:
            doc = corpus.resolve(name)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

        found = [f"p.{n}: {line.strip()}"
                 for n, text in enumerate(corpus.docs[doc][:pages], 1)
                 for line in text.splitlines() if _HEADING.match(line)]
        if not found:
            return (f"No headings found in the first {pages} pages of {doc} — "
                    "it may be scanned or unusually formatted. Use read_document.")
        return "\n".join(found[:60])

    return [document_outline]
```

### 5b. `agents/writer/tools.py`

```python
"""Tools private to the writer.

# A tool sees ONLY its own arguments. It cannot read the scratchpad — that
# belongs to deepagents' filesystem middleware, and the agent reads it with
# read_file. So a tool takes what it needs as parameters, or closes over the
# corpus.
"""

from __future__ import annotations

from langchain_core.tools import tool


def _norm(s: str) -> str:
    """PDF extraction leaves ragged whitespace, so compare on a flattened copy —
    otherwise a correct quote fails because of a line break."""
    return " ".join(s.split()).lower()


def make_tools(corpus) -> list:
    @tool
    def verify_quote(name: str, page: int, text: str) -> str:
        """Check a quote really appears on the page you are about to cite.

        Call this before writing any verbatim quote or any claim that leans on
        exact wording. Returns OK, the page it is actually on, or NOT FOUND — in
        which case do not cite it."""
        try:
            doc = corpus.resolve(name)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

        pages = corpus.docs[doc]
        needle = _norm(text)
        if not needle:
            return "ERROR: text is required"
        if not 1 <= page <= len(pages):
            return f"ERROR: {doc} has {len(pages)} pages; {page} is out of range."
        if needle in _norm(pages[page - 1]):
            return f"OK — found on {doc} p.{page}."

        hits = [i for i, p in enumerate(pages, 1) if needle in _norm(p)]
        if hits:
            return (f"NOT on p.{page}. It is on {doc} p.{hits[0]}"
                    f"{' (and others)' if len(hits) > 1 else ''}. "
                    "Correct the citation.")
        return (f"NOT FOUND anywhere in {doc}. Do not cite this as a quote — "
                "either you are paraphrasing, or it came from another document.")

    return [verify_quote]
```

### 5c. `agents/comparer/subagents/doc_analyst/tools.py`

```python
def make_tools(corpus) -> list:
    """doc-analyst has no tools of its own, and returning an empty list is what
    keeps it that way: build_agent leaves the `tools` key out of the subagent
    spec entirely, so it INHERITS the comparer's tools — including the scratchpad
    tools it needs to write notes, and document_outline.

    A non-empty list here OVERRIDES that inheritance. Check what the subagent
    still has before you do it.
    """
    return []
```

### 5d. Tell the agents the tools exist

A tool the prompt never mentions rarely gets called. Make the **smallest
possible** edit to the "Your tools" block of each prompt — add the line, change
nothing else:

- `agents/comparer/prompt.md` — add `document_outline(name, pages)` under THE
  DOCUMENTS, matching the existing two-column style. In the SURVEY step, change
  the instruction to outline first, then read only what looks relevant.
- `agents/writer/prompt.md` — add `verify_quote(name, page, text)`, and one
  sentence in SYNTHESIZE: verify before quoting.
- `agents/comparer/subagents/doc_analyst/prompt.md` — add `document_outline` to
  its tool list, one line.

Do not reflow, retitle or improve any other part of these prompts.

## 6. `skills.py` — per owner, no global library

Keep progressive disclosure exactly as it works today: skills are mounted into
the scratchpad at `/skills/<owner>/<skill>/SKILL.md`, deepagents'
`SkillsMiddleware` lists their name and description in the prompt, and the body
is read on demand. **Do not inline skills into prompts.**

What changes is only *where they are looked up*. There is no merged library and
no `shared/` directory: an agent's skills resolve against its own `skills/`
folder, a subagent's against its own. `evidence-citations` therefore exists
twice — copy it into `agents/writer/skills/` and
`agents/comparer/subagents/doc_analyst/skills/`, and delete `shared/`.

Delete from the current file:
- the frontmatter regex, the YAML parse, and the `name`/`description` fields on
  `Skill` — deepagents re-parses the frontmatter out of the mounted file itself,
  so all this project needs is the folder name and the file text
- the name-must-match-folder check
- `MAX_SUPPORT_BYTES`, `SUPPORT_SUFFIXES` and the supporting-file walk — no skill
  has supporting files; mount `SKILL.md` only
- `default_roots()`, `load_library()`, `resolve()`, and the duplicate-name error

Keep: `mount()`, `source_path()`, `is_mounted()` and the `FileData` shape
verbatim — that is what makes the mount work. `SKILL.md` is still mounted with
its frontmatter intact.

Add `skill_files`, moved here from `agents/__init__.py`, resolving folders
per owner:

```python
def skill_files(cfg, role, agents_dir=AGENTS_DIR) -> dict:
    """The scratchpad files an agent must be invoked with for its skills to load.

    Covers the role AND every subagent it can spawn, because a subagent inherits
    the parent's state (minus its messages). Each owner gets its own namespace,
    so inheriting the files does not mean inheriting the grant.
    """
```

Each owner reads from `agents/<role>/skills/<name>/SKILL.md` and
`agents/<role>/subagents/<dir>/skills/<name>/SKILL.md`.

The subagent's *spec name* is hyphenated (`doc-analyst`) but its *directory* is
not (`doc_analyst`), so the loader must know the mapping. Have `config.py` record
it on the agent dict as `a["subagent_dirs"] = {"doc-analyst": "doc_analyst"}`.
Put it on the **agent**, never on the subagent spec — anything on the spec is
passed straight to `create_deep_agent`.

Validation stays at config-load time: a skill named in an `agent.yaml` or
`subagent.yaml` with no matching folder raises, naming the path it looked in.

## 7. `config.py`

Absorb `paths.py` (`PACKAGE_DIR`, `REPO_ROOT`, `CONFIG_PATH`, `ENV_PATH`,
`AGENTS_DIR`) and `core/tracing.py` (`setup_langsmith`).

**Delete `${VAR}` substitution** — the regex, the recursive `sub()`, and the
`${VAR:-default}` syntax in every YAML file. Put literal values in `config.yaml`
(`provider: databricks`, `endpoint: databricks-claude-sonnet-4-5`, and so on).
Credentials were never in the YAML and do not change: keep `load_dotenv()`, and
`model.py` / the LangChain SDKs keep reading `DATABRICKS_TOKEN`,
`AZURE_OPENAI_API_KEY`, `LANGSMITH_API_KEY` from the environment. If any value
genuinely must come from the environment, read `os.environ` at the one place
that uses it.

`task_prompt` now comes from `task: |` in `agent.yaml`, not `task.md`. Every
other merged-config key keeps its exact current shape:

```
cfg["model"] ["docs"] ["run"] ["review"] ["langsmith"] ["question"]
cfg["agents"][role]["system_prompt"] ["task_prompt"] ["reads"] ["writes"]
                   ["skills"] ["model"] ["subagents"] ["subagent_dirs"] ["report"]
```

Keep the per-agent `model:` override merging over the global block — a cheaper
endpoint per agent is the point. Keep `agents_dir` injectable for tests.

## 8. `graph.py`, `draw.py`, `app.py`

**`graph.py`** absorbs `FlowState`, `file_merge`, `select` (from `state.py`) and
`stream`, `run` (from `core/stream.py`). `deep_node` calls
`build_agent(role, cfg, corpus, model=model)` and `skill_files(cfg, role)`.
Everything about the graph shape, the gates, the revise loop and the reducers
stays exactly as it is. Add the three-line zero-arg `studio_flow()` for
`langgraph.json`.

**`draw.py`** at the repo root. Keep the Mermaid rendering, drop the argparse
surface down to: no arguments writes `flow.mmd` and prints it; `--png` / `--svg`
render via mermaid-cli if Node is available. Output goes to the repo root. It
imports `STAGES`, `GATES`, `stage_names` from `doc_comparer.graph` and
`load_config` from `doc_comparer.config`.

**`app.py`** changes imports only: `from doc_comparer.renderer import MARKS`,
`from doc_comparer.config import REPO_ROOT`, and whatever the trimmed package
`__init__` exports. Do not restructure the Streamlit app.

**`__init__.py`** re-exports only what `app.py`, `draw.py` and the tests
actually import. Nothing for symmetry.

## 9. Tests

Flatten to `tests/` with no subdirectories: `helpers.py`, `test_config.py`,
`test_corpus.py`, `test_skills.py`, `test_agents.py`, `test_graph.py`.

- merge `test_flow.py` + `test_review.py` into `test_graph.py`; merge
  `test_comparer.py` + `test_writer.py` into `test_agents.py`
- update every import and every `AGENTS[role](...)` call to
  `build_agent(role, cfg, corpus, **kw)`
- `test_adding_a_stage_is_a_node_and_an_edge`: monkeypatch a plain entry
  (`{"tools": lambda c: [], "subagent_tools": {}}`) into `AGENTS` and let
  `build_agent` do the work — delete the hand-written `build_reviewer`. The test
  then proves something better: a new stage needs no new Python at all.
- drop the two assertions that read `Skill.description` / `Skill.body`
- **new tests**, in the no-model no-network style of `test_corpus.py`:
  `verify_quote` (OK on the right page; names the correct page when miscited;
  NOT FOUND for an invented quote; survives a line break mid-quote) and
  `document_outline` (finds a heading; returns the guidance line when there are
  none). One assertion that `doc-analyst` still receives `write_file` and
  `document_outline` by inheritance.
- trim `test_graph.py` where two tests assert the same thing. Keep the ones that
  cover the reads/writes contract, `file_merge`, resume-without-re-running, and
  each of the three gate answers.

## 10. Phases — `pytest -q` green after each

1. **Flatten.** `git mv` model/skills/corpus/renderer to the package root; merge
   `state.py` + `core/stream.py` into `graph.py`, `paths.py` + `core/tracing.py`
   into `config.py`; delete the empty directories. Imports only.
2. **Delete.** `apps/`, both `middleware.py`, `registry.py`,
   `agents/__init__.py`, the studio scatter. `task.md` → `agent.yaml`.
   `${VAR}` → literals.
3. **`agent.py`.** One `build_agent` + the AGENTS table; agent `__init__.py`
   files become docstrings.
4. **`skills.py`.** Per-owner rewrite, `shared/` deleted, `evidence-citations`
   copied into two agent folders, `subagent_dirs` added in `config.py`.
5. **Tools.** `make_tools` everywhere, the two example tools, the prompt lines.
6. **`draw.py`** to the root; `app.py` imports fixed.
7. **Tests** flattened and merged; new tool tests.
8. **Docs.**

Commit each phase separately with a message naming it.

## 11. Docs

`ARCHITECTURE.md` is 1,148 lines describing a structure that has now changed
three times. **Rewrite it to about 250 lines**: the flow, the three-layer split,
the seven modules and what each is for, how a stage hands off, and the traps
(subagent tool inheritance; skills only appear if mounted; expensive work must
not share a node with `interrupt()`; the checkpointer belongs to the parent).
Move any rationale worth keeping from a module docstring into it.

Cap module docstrings at about six lines. Keep every inline `#` comment that
warns about a trap — those are the ones that stop bugs.

`README.md`: update the tree, the setup steps (`pip install -e .`, then
`streamlit run app.py`), the "adding a stage / tool / skill" sections, and drop
every mention of the terminal CLI.

## 12. Do not

- Do not change the graph shape, the review gates, the reads/writes globs, or
  `file_merge`.
- Do not inline skills into prompts, or remove the mount / owner namespacing.
  Progressive disclosure is a requirement.
- Do not flatten the subagent into loose files — it keeps its directory.
- Do not change any `SKILL.md` body, or any prompt beyond §5d.
- Do not add a base class, a plugin loader, `importlib` discovery, an
  `AgentSpec` type, a `builder` escape hatch, or type protocols for tools.
- Do not upgrade or add dependencies. The pins in `requirements.txt` are
  verified-working-together.
- Do not delete `sample_docs/`, `flow.png`, `flow.mmd`, `flow.svg`, or
  `COMPARISON.md`.
- Do not rename the `doc_comparer` package, or the `comparer` / `writer` /
  `doc-analyst` names.

## 13. Verify and report

- [ ] `pytest -q` — all passing; report old and new counts
- [ ] `grep -rn "create_deep_agent" src` → exactly one hit, in `agent.py`
- [ ] `grep -rn "TOOLS\|MIDDLEWARE\|\${" src config.yaml` → nothing
- [ ] `ls src/doc_comparer/*.py` → exactly 8 files (7 modules + `__init__.py`)
- [ ] `grep -rn "^from\|^import" src/doc_comparer/agents/*/__init__.py
      src/doc_comparer/agents/*/subagents/*/__init__.py` → nothing
- [ ] `python -c "from doc_comparer.config import load_config; c=load_config();
      print(sorted(c['agents']), [a['task_prompt'][:20] for a in c['agents'].values()])"`
- [ ] a scripted-model test shows the comparer with `document_outline` and not
      `verify_quote`, the writer with `verify_quote` and not `document_outline`,
      and `doc-analyst` with `document_outline` **and** `write_file`
- [ ] `python draw.py` writes `flow.mmd` at the repo root
- [ ] `streamlit run app.py` loads without error
- [ ] report the line count of `src/` before and after

Finish with a short report: what you deleted, what moved where, the before/after
line and file counts, what you moved into `ARCHITECTURE.md`, and anything you
judged too risky to simplify and left alone.
