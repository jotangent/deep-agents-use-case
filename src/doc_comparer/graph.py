"""The parent graph: ingest, then one node per stage, wired by hand.

Each deep agent is a node. The handoff between them is the `files` scratchpad,
never the message list: every stage is invoked with a FRESH conversation plus
the files its `reads` globs select, which is what deepagents already does for
its own subagents. Stage boundaries are checkpointed, so a failed later stage
resumes without re-reading the PDFs.

The graph is written out in `build_flow` rather than read off the config, so
the shape lives in one readable place and a branch or a loop is an edit here
rather than a new config feature. `ingest` is built in — it is the one node
that is mechanism rather than behaviour. Adding a stage is a directory under
`agents/`, one line in `agents/registry.py`, plus a node and an edge below.

Each stage is followed by a review gate: a node that shows the human what the
stage wrote and waits. Approve continues, edits are merged into the scratchpad,
and revise loops back to the same stage with the comments attached. The gate is
its own node rather than a tail on `deep_node` because LangGraph re-runs a node
from the top when you resume it — anything expensive sharing a node with an
`interrupt()` would run twice. `review.enabled: false` makes every gate a
no-op, which is what the terminal script uses.
"""

from __future__ import annotations

import operator
from fnmatch import fnmatch
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .agents import skill_files
from .agents.registry import AGENTS
from .corpus import Corpus
from .renderer import Renderer
from .skills import Skill, is_mounted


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

    The Corpus is deliberately absent: it is megabytes of extracted PDF text
    and would land in every checkpoint. Only `folder` is kept, which is enough
    to rebuild it deterministically with no model and no network.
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


def deep_node(role: str, cfg: dict, *, corpus: Corpus, model=None,
              library: dict[str, Skill] | None = None):
    """One deep agent as a graph node.

    Invokes it with a fresh message list, its mounted skills, and the files its
    `reads` globs select; returns only the files its `writes` globs claim — so a
    stage cannot quietly leak scratch work into the next one.

    Mounted skills are stripped from the output even when a permissive `writes`
    glob would match them: they are an input to this stage, not its work, and
    the next stage mounts its own.

    On a revise the stage is also seeded with its own previous `writes` and told
    what the human asked for. The seeding is not optional: `comparer` has
    `reads: []`, so without it the stage would be asked to revise a draft it
    cannot see.
    """
    a = cfg["agents"][role]

    def node(state: FlowState) -> dict:
        agent = AGENTS[role](cfg, corpus, model=model, library=library)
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
            "files": {**skill_files(cfg, role, library),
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

    LangGraph re-executes a node from the top when you resume it, so everything
    beside the `interrupt()` runs twice. That is the whole reason this is its
    own node rather than a tail on `deep_node`: here, running twice costs a dict
    comprehension.

    The human is shown everything the stage wrote and may edit the subset the
    NEXT stage will actually read — for the last gate, its own output. Both come
    off the config, so no filename is written down here.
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
    """The interrupt payload if the flow is paused, else None.

    `StateSnapshot.interrupts` is the flat view langgraph 1.2 added over
    `.tasks[*].interrupts`; either would work, this one does not care which task
    raised it.
    """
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

    The gates are listed only when they can actually pause, so the breadcrumb
    matches the run rather than the wiring. No cfg means no gates, which is the
    shape `main.py` runs in.
    """
    gated = bool(cfg and (cfg.get("review") or {}).get("enabled"))
    names = ["ingest"]
    for role in STAGES:
        names.append(role)
        if gated and role in GATES:
            names.append(GATES[role])
    return names


def build_flow(cfg: dict, corpus: Corpus, *, models: dict | None = None,
               checkpointer=None, library: dict[str, Skill] | None = None):
    """Compile the parent graph:

        START -> ingest -> comparer -> review_compare -> writer -> review_report -> END
                              ^             |              ^           |
                              +-- revise ---+              +-- revise -+

    The checkpointer goes on the parent ONLY — each agent inherits it as a
    subgraph, and passing one to create_deep_agent too would open a second
    namespace. `models` maps a role to a model instance so tests need no
    provider; `checkpointer` is injectable so a run can resume across builds;
    `library` is injectable so a test can mount skills from a tmp folder.

    The gates are always wired; `review.enabled` decides whether they pause. A
    disabled gate returns nothing and routes straight on, so the graph is the
    old linear one with two extra no-ops in it.

    The shape is spelled out below rather than looped over. A stage that should
    fan out or branch is an edge to add here — the node building, the
    reads/writes contract and the skill mounting are already per-role, so it is
    an edge and a node, not a rewrite.
    """
    models = models or {}

    def stage(role: str):
        return deep_node(role, cfg, corpus=corpus,
                         model=models.get(role), library=library)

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

    Returns as soon as a gate pauses, too — ask `pending_review` which it was,
    and resume by streaming a `Command(resume=...)` on the same thread_id.
    """
    return stream(flow, {"question": question, "files": {}, "stage_notes": [],
                         "reviews": []}, cfg, renderer)


def studio_flow():
    """Zero-argument factory for LangGraph Studio, named in langgraph.json.

    `build_flow` needs a loaded config and a built Corpus, and Studio loads a
    graph by calling a factory with no arguments — so it cannot be pointed at
    `build_flow` itself. This is a wrapper around it, not a change to it: the
    folder comes from DOC_FOLDER because Studio has nobody to ask.
    """
    from .agents import studio_inputs

    return build_flow(*studio_inputs())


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

    `files` seeds the scratchpad — pass `skill_files(cfg, role)` here if the
    agent was built with skills, or they will not be in the prompt.
    """
    return stream(agent, {"messages": [{"role": "user", "content": question}],
                          "files": files or {}}, cfg, renderer)
