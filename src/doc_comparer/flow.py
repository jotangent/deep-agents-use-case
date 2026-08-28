"""The document-comparer flow: ingest, comparer, review, writer, review.

The corpus stops here. Framework code (nodes.py, agent.py) never sees it. The
shape is spelled out in `build_flow` rather than read off the config, so a
branch or a loop is an edit there. Adding a stage: a directory under agents/,
a node and an edge below.
"""

from __future__ import annotations

import os

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .agents.comparer import tools as comparer_tools
from .agents.comparer.subagents.doc_analyst import tools as doc_analyst_tools
from .agents.writer import tools as writer_tools
from .config import load_config
from .corpus import Corpus
from .nodes import (
    FlowState, deep_node, gate_node, gate_route, stream,
)
from .renderer import Renderer

# The stages, in the order build_flow wires them. `ingest` is not here: it is
# built in, and has no directory under `agents/`. Keep this in step with
# build_flow.
STAGES = ["comparer", "writer"]

# The review gate that follows each stage. Also in step with build_flow.
GATES = {"comparer": "review_compare", "writer": "review_report"}


def ingest_node(corpus: Corpus):
    """Record what the corpus is. The text itself stays in the closure."""
    def ingest(state: FlowState) -> dict:
        return {
            "folder": str(corpus.folder),
            "stage_notes": [{"stage": "ingest",
                             "docs": {n: len(p) for n, p in corpus.docs.items()}}],
        }
    return ingest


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
    header = ("# This run\nCorpus:\n" +
              "\n".join(f"  - {n} ({len(p)} pages)"
                        for n, p in corpus.docs.items()) + "\n\n")

    # The corpus becomes tool lists and a prompt header here, and nothing
    # downstream of this line knows what it was.
    tools = {"comparer": comparer_tools.make_tools(corpus),
             "writer": writer_tools.make_tools(corpus)}
    subagent_tools = {
        # Keyed by the name deepagents delegates to, not the directory name.
        "comparer": {"doc-analyst": doc_analyst_tools.make_tools(corpus)},
        "writer": {},
    }

    def stage(role: str):
        return deep_node(role, cfg, tools=tools[role],
                         subagent_tools=subagent_tools[role], header=header,
                         model=(models or {}).get(role))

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


def flow():
    """Zero-argument factory for LangGraph Studio, named in langgraph.json.

    Studio has nobody to ask for a folder, so DOC_FOLDER supplies it.
    """
    cfg = load_config()
    return build_flow(cfg, Corpus(os.environ["DOC_FOLDER"], cfg.get("docs") or {}))
