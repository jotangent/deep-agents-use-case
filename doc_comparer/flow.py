"""The parent graph: ingest, then one node per stage in `flow:`.

Each deep agent is a node. The handoff between them is the `files` scratchpad,
never the message list: every stage is invoked with a FRESH conversation plus
the files its `reads` globs select, which is what deepagents already does for
its own subagents. Stage boundaries are checkpointed, so a failed later stage
resumes without re-reading the PDFs.

Nothing here names a stage. `ingest` is built in — it is the one node that is
mechanism rather than behaviour — and everything after it comes from `flow:` in
agent_config.yaml, in order. Adding a stage is an entry in `agents:` with its
reads/writes globs and its name in `flow:`; this file does not change.
"""

from __future__ import annotations

import operator
from fnmatch import fnmatch
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .agent import build_agent, skill_files, stream
from .corpus import Corpus
from .renderer import Renderer
from .skills import Skill, is_mounted


def file_merge(left: dict | None, right: dict | None) -> dict:
    """Merge one stage's file writes into the scratchpad.

    Matches deepagents' delta semantics, including a None value DELETING the
    key. A plain dict channel would let each stage clobber the last one's work.
    """
    merged = dict(left or {})
    for path, data in (right or {}).items():
        if data is None:
            merged.pop(path, None)
        else:
            merged[path] = data
    return merged


class FlowState(TypedDict):
    """What crosses a stage boundary — and nothing more.

    The Corpus is deliberately absent: it is megabytes of extracted PDF text
    and would land in every checkpoint. Only `folder` is kept, which is enough
    to rebuild it deterministically with no model and no network.
    """

    question: str
    folder: str
    files: Annotated[dict, file_merge]
    stage_notes: Annotated[list[dict], operator.add]
    report: str


def select(files: dict, globs: list[str]) -> dict:
    """The files matching any of `globs` — the contract between two stages."""
    return {p: d for p, d in files.items() if any(fnmatch(p, g) for g in globs)}


def ingest_node(corpus: Corpus):
    """Record what the corpus is. The text itself stays in the closure."""
    def ingest(state: FlowState) -> dict:
        return {
            "folder": str(corpus.folder),
            "stage_notes": [{"stage": "ingest",
                             "docs": {n: len(p) for n, p in corpus.docs.items()}}],
        }
    return ingest


def deep_node(role: str, cfg: dict, *, corpus: Corpus, model=None,
              library: dict[str, Skill] | None = None):
    """One deep agent as a graph node.

    Invokes it with a fresh message list, its mounted skills, and the files its
    `reads` globs select; returns only the files its `writes` globs claim — so a
    stage cannot quietly leak scratch work into the next one.

    Mounted skills are stripped from the output even when a permissive `writes`
    glob would match them: they are an input to this stage, not its work, and
    the next stage mounts its own.
    """
    a = cfg["agents"][role]

    def node(state: FlowState) -> dict:
        agent = build_agent(cfg, corpus, model=model, role=role, library=library)
        result = agent.invoke({
            "messages": [{"role": "user",
                          "content": f"{a['task_prompt']}\n\n## This run\n{state['question']}"}],
            "files": {**skill_files(cfg, role, library),
                      **select(state.get("files") or {}, a["reads"])},
        })
        written = {p: d for p, d in select(result.get("files") or {}, a["writes"]).items()
                   if not is_mounted(p)}
        out = {"files": written,
               "stage_notes": [{"stage": role, "wrote": sorted(written)}]}
        if path := a.get("report"):
            out["report"] = (written.get(path) or {}).get("content", "")
        return out

    return node


def stage_names(cfg: dict) -> list[str]:
    """Every node of the parent graph, in order — what a front end labels."""
    return ["ingest", *cfg["flow"]]


def build_flow(cfg: dict, corpus: Corpus, *, models: dict | None = None,
               checkpointer=None, library: dict[str, Skill] | None = None):
    """Compile the parent graph: ingest, then `flow:` in order, then END.

    The checkpointer goes on the parent ONLY — each agent inherits it as a
    subgraph, and passing one to create_deep_agent too would open a second
    namespace. `models` maps a role to a model instance so tests need no
    provider; `checkpointer` is injectable so a run can resume across builds;
    `library` is injectable so a test can mount skills from a tmp folder.

    The graph is linear on purpose. A stage that should fan out or loop is a
    branch to add here, not a shape to guess at in advance — but the node
    building, the reads/writes contract and the skill mounting are already
    per-role, so adding one is an edge, not a rewrite.
    """
    models = models or {}
    g = StateGraph(FlowState)
    g.add_node("ingest", ingest_node(corpus))
    g.add_edge(START, "ingest")

    previous = "ingest"
    for role in cfg["flow"]:
        g.add_node(role, deep_node(role, cfg, corpus=corpus,
                                   model=models.get(role), library=library))
        g.add_edge(previous, role)
        previous = role

    g.add_edge(previous, END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def run_flow(flow, question: str, cfg: dict, renderer: Renderer) -> dict:
    """Stream the flow, rendering live, and return the final parent state."""
    return stream(flow, {"question": question, "files": {}, "stage_notes": []},
                  cfg, renderer)
