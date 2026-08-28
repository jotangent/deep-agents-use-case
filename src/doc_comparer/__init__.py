"""Document Comparer — a parent LangGraph whose nodes are deep agents.

Three layers, and the directories say which is which:

    core/      the shared modules this project owns — model, tracing, the
               skills library, streaming. The plumbing around a run, not the
               agent harness: that is deepagents, in the lockfile. Names no
               agent.
    agents/    one directory per agent, each holding everything that agent is:
               its prompts, its globs, its tools, its skills, its subagents.
    the rest   orchestration — config.py assembles the merged config, state.py
               says what crosses a stage boundary, graph.py wires the stages,
               io/ shows a run, shared/ holds what two agents both need.

`apps/cli.py` and `app.py` are the two front ends; both drive the
same flow. `io/mermaid.py` draws the graph from the same config, without running
anything.

Exported here is the surface a front end needs. An agent's own tools, middleware
and prompts are deliberately NOT exported: they belong to that agent, and the
graph reaches every agent through `agents/registry.py` instead.
"""

from __future__ import annotations

from .agents import skill_files
from .agents.registry import AGENTS
from .config import load_config
from .graph import (
    GATES, STAGES, build_flow, pending_review, run_flow, stage_names,
)
from .core import (
    Skill, load_library, mount, resolve, run, setup_langsmith, stream,
)
from .io.renderer import Renderer
from .shared.tools.corpus import Corpus, make_doc_tools
from .state import FlowState, file_merge, select

__all__ = [
    "load_config", "Corpus", "make_doc_tools", "Renderer",
    "Skill", "load_library", "mount", "resolve",
    "AGENTS", "skill_files", "run", "stream", "setup_langsmith",
    "FlowState", "file_merge", "select",
    "GATES", "STAGES", "build_flow", "pending_review", "run_flow", "stage_names",
]
