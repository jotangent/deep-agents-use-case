"""The parent graph: state, ingest, one node per stage, the gates, streaming.

Each deep agent is a node. The handoff between them is the `files` scratchpad,
never the message list. The shape is spelled out in `build_flow` rather than
read off the config, so a branch or a loop is an edit there. Adding a stage: a
directory under agents/, an entry in agent.py's AGENTS table, a node and an
edge. See ARCHITECTURE.md for why the seam is shaped this way.
"""

from __future__ import annotations

import operator
import os
from fnmatch import fnmatch
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .agent import build_agent
from .config import load_config
from .corpus import Corpus
from .renderer import Renderer
from .skills import is_mounted, skill_files


# ── what crosses a stage boundary ──────────────────────────────────────────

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

    The Corpus is deliberately absent: megabytes of PDF text that would land in
    every checkpoint. `folder` is enough to rebuild it, with no model and no
    network.
    """

    question: str
    folder: str
    files: Annotated[dict, file_merge]
    stage_notes: Annotated[list[dict], operator.add]
    reviews: Annotated[list[dict], operator.add]   # {"stage", "action", "comments"}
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


def revisions(state: FlowState, role: str) -> list[dict]:
    """The revise requests a human has made of this role, oldest first."""
    return [r for r in (state.get("reviews") or [])
            if r.get("stage") == role and r.get("action") == "revise"]


def deep_node(role: str, cfg: dict, *, corpus: Corpus, model=None):
    """One deep agent as a graph node.

    Invoked with a fresh message list, its mounted skills and the files its
    `reads` globs select; returns only what its `writes` globs claim, so a stage
    cannot leak scratch work into the next one. On a revise it is also seeded
    with its own previous output — `comparer` has `reads: []`, so without that
    it would be asked to revise a draft it cannot see.
    """
    a = cfg["agents"][role]

    def node(state: FlowState) -> dict:
        agent = build_agent(role, cfg, corpus, model=model)
        task, globs = a["task_prompt"], a["reads"]
        if asked := revisions(state, role):
            globs = [*globs, *a["writes"]]
            # replace, not format: a revision_prompt is free text and may hold
            # braces of its own. Only the latest round's comments are sent —
            # earlier ones were already addressed in the files it is handed.
            prompt = (cfg.get("review") or {}).get("revision_prompt", "")
            task = prompt.replace("{comments}", asked[-1].get("comments", "")) + "\n\n" + task
        result = agent.invoke({
            "messages": [{"role": "user",
                          "content": f"{task}\n\n## This run\n{state['question']}"}],
            "files": {**skill_files(cfg, role),
                      **select(state.get("files") or {}, globs)},
        })
        written = {p: d for p, d in select(result.get("files") or {}, a["writes"]).items()
                   if not is_mounted(p)}
        out = {"files": written,
               "stage_notes": [{"stage": role, "wrote": sorted(written)}]}
        if path := a.get("report"):
            out["report"] = (written.get(path) or {}).get("content", "")
        return out

    return node


def gate_node(role: str, cfg: dict, next_role: str | None = None):
    """The human review gate that follows `role` — one node, deliberately tiny.

    LangGraph re-executes a node from the top on resume, so everything beside
    the `interrupt()` runs twice. That is why this is its own node rather than a
    tail on `deep_node`: here, running twice costs a dict comprehension. The
    human sees everything the stage wrote and may edit the subset the NEXT stage
    reads — for the last gate, its own output. Both come off the config.
    """
    a = cfg["agents"][role]

    def gate(state: FlowState) -> dict:
        if not cfg["review"]["enabled"]:
            return {}
        files = state.get("files") or {}
        shown = select(files, a["writes"])
        globs = cfg["agents"][next_role]["reads"] if next_role else a["writes"]
        answer = interrupt({
            "stage": role,
            "files": {p: d.get("content", "") for p, d in shown.items()},
            "editable": sorted(select(shown, globs)),
        })
        out = {"reviews": [{"stage": role,
                            "action": answer["action"],
                            "comments": answer.get("comments", "")}]}
        if edits := answer.get("files"):
            out["files"] = {p: {**files[p], "content": t} for p, t in edits.items()}
        return out

    return gate


def gate_route(role: str, next_node: str):
    """Where a gate goes next: back to its own stage on revise, else onward."""
    def route(state: FlowState) -> str:
        last = (state.get("reviews") or [{}])[-1]
        return role if last.get("action") == "revise" else next_node
    return route


def pending_review(flow, thread_id: str) -> dict | None:
    """The interrupt payload if the flow is paused, else None."""
    snap = flow.get_state({"configurable": {"thread_id": thread_id}})
    return snap.interrupts[0].value if snap.interrupts else None


# The stages, in the order build_flow wires them. `ingest` is not here: it is
# built in, and has no directory under `agents/`. Keep this in step with
# build_flow.
STAGES = ["comparer", "writer"]

# The review gate that follows each stage. Also in step with build_flow.
GATES = {"comparer": "review_compare", "writer": "review_report"}


def stage_names(cfg: dict | None = None) -> list[str]:
    """Every node of the parent graph, in order — what a front end labels.

    Gates are listed only when they can actually pause, so a breadcrumb matches
    the run rather than the wiring.
    """
    gated = bool(cfg and (cfg.get("review") or {}).get("enabled"))
    names = ["ingest"]
    for role in STAGES:
        names.append(role)
        if gated and role in GATES:
            names.append(GATES[role])
    return names


def build_flow(cfg: dict, corpus: Corpus, *, models: dict | None = None,
               checkpointer=None):
    """Compile the parent graph:

        START -> ingest -> comparer -> review_compare -> writer -> review_report -> END
                              ^             |              ^           |
                              +-- revise ---+              +-- revise -+

    The checkpointer goes on the parent ONLY — each agent inherits it as a
    subgraph, and passing one to create_deep_agent too would open a second
    namespace. `models` maps a role to a model instance so tests need no
    provider. The gates are always wired; `review.enabled` decides whether they
    pause, so a disabled run is the linear graph with two no-ops in it.
    """
    models = models or {}

    def stage(role: str):
        return deep_node(role, cfg, corpus=corpus, model=models.get(role))

    g = StateGraph(FlowState)
    g.add_node("ingest", ingest_node(corpus))
    g.add_node("comparer", stage("comparer"))
    g.add_node("writer", stage("writer"))
    g.add_node("review_compare", gate_node("comparer", cfg, "writer"))
    g.add_node("review_report", gate_node("writer", cfg))

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "comparer")
    g.add_edge("comparer", "review_compare")
    g.add_conditional_edges("review_compare", gate_route("comparer", "writer"),
                            {"comparer": "comparer", "writer": "writer"})
    g.add_edge("writer", "review_report")
    g.add_conditional_edges("review_report", gate_route("writer", END),
                            {"writer": "writer", END: END})

    return g.compile(checkpointer=checkpointer or MemorySaver())


def run_flow(flow, question: str, cfg: dict, renderer: Renderer) -> dict:
    """Stream the flow, rendering live, and return the final parent state.

    Returns as soon as a gate pauses too — ask `pending_review` which it was,
    and resume with a `Command(resume=...)` on the same thread_id.
    """
    return stream(flow, {"question": question, "files": {}, "stage_notes": [],
                         "reviews": []}, cfg, renderer)


def studio_flow():
    """Zero-argument factory for LangGraph Studio, named in langgraph.json.

    Studio has nobody to ask for a folder, so DOC_FOLDER supplies it.
    """
    cfg = load_config()
    return build_flow(cfg, Corpus(os.environ["DOC_FOLDER"], cfg.get("docs") or {}))


# ── streaming a run ────────────────────────────────────────────────────────

def stream(graph, inputs, cfg: dict, renderer: Renderer) -> dict:
    """Stream any graph, rendering live, and return the final top-level state.

    `subgraphs=True` is what makes a staged agent's work visible: events from
    inside a node-invoked agent surface here with a namespace, which the
    renderer turns into a stage banner and an indent.
    """
    final = {}
    for event in graph.stream(
        inputs,
        config={"recursion_limit": cfg.get("recursion_limit", 200),
                "configurable": {"thread_id": cfg.get("thread_id", "compare")}},
        stream_mode=["updates", "values"],
        subgraphs=True,
    ):
        ns, mode, payload = event if len(event) == 3 else ((), "updates", event[-1])
        if mode == "updates":
            renderer.handle(ns, payload)
        elif mode == "values" and not ns and isinstance(payload, dict):
            final = payload
    return final


def run(agent, question: str, cfg: dict, renderer: Renderer,
        files: dict | None = None) -> dict:
    """Stream one bare deep agent, without the flow around it.

    `files` seeds the scratchpad — pass `skill_files(cfg, role)` if the agent
    was built with skills, or they will not be in its prompt.
    """
    return stream(agent, {"messages": [{"role": "user", "content": question}],
                          "files": files or {}}, cfg, renderer)
