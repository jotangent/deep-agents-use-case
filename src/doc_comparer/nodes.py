"""Framework: the state a flow carries, a deep agent as a node, and streaming.

The handoff between two nodes is the `files` scratchpad, never the message
list. Nothing here knows which nodes exist or what order they run in — that is
the app's `flow.py`. See ARCHITECTURE.md.
"""

from __future__ import annotations

import operator
from fnmatch import fnmatch
from typing import Annotated, TypedDict

from langgraph.types import interrupt

from .agent import build_agent
from .renderer import Renderer
from .skills import is_mounted, skill_files


# ── what crosses a node boundary ───────────────────────────────────────────

def file_merge(left: dict | None, right: dict | None) -> dict:
    """Merge one node's file writes into the scratchpad.

    Matches deepagents' delta semantics, including a None value DELETING the
    key. A plain dict channel would let each node clobber the last one's work.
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

    The resource a run reads is deliberately absent: it would land in every
    checkpoint. `folder` is enough for the app to rebuild it, with no model and
    no network.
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


def revisions(state: FlowState, role: str) -> list[dict]:
    """The revise requests a human has made of this role, oldest first."""
    return [r for r in (state.get("reviews") or [])
            if r.get("stage") == role and r.get("action") == "revise"]


# ── a deep agent as a node ─────────────────────────────────────────────────

def deep_node(role: str, cfg: dict, *, tools=(), subagent_tools=None,
              model=None, header=""):
    """One deep agent as a graph node.

    Invoked with a fresh message list, its mounted skills and the files its
    `reads` globs select; returns only what its `writes` globs claim, so a stage
    cannot leak scratch work into the next one. On a revise it is also seeded
    with its own previous output — a stage with `reads: []` would otherwise be
    asked to revise a draft it cannot see.

    `tools`, `subagent_tools` and `header` are passed straight to `build_agent`:
    the caller built them, and nothing here looks inside.
    """
    a = cfg["agents"][role]

    def node(state: FlowState) -> dict:
        agent = build_agent(role, cfg, tools=tools, subagent_tools=subagent_tools,
                            model=model, header=header)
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


# ── the human review gate ──────────────────────────────────────────────────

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
