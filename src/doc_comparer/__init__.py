"""Document Comparer — a parent LangGraph whose nodes are deep agents.

Seven modules beside this one: config, corpus, skills, model, agent, nodes,
flow, renderer. `agents/<name>/` holds everything one agent is. `app.py` is the front
end and `draw.py` draws the flow; both live at the repo root.

Exported here is the surface those two need. An agent's own tools and prompts
are deliberately not exported: they belong to that agent.
"""

from __future__ import annotations

from .agent import AGENTS, build_agent
from .flow import GATES, STAGES, build_flow, run_flow, stage_names
from .nodes import (
    FlowState, file_merge, pending_review, run, select, stream,
)
from .config import load_config, setup_langsmith
from .corpus import Corpus
from .renderer import Renderer
from .skills import mount, skill_files, source_path

__all__ = [
    "load_config", "Corpus", "Renderer",
    "mount", "source_path",
    "AGENTS", "build_agent", "skill_files", "run", "stream", "setup_langsmith",
    "FlowState", "file_merge", "select",
    "GATES", "STAGES", "build_flow", "pending_review", "run_flow", "stage_names",
]
