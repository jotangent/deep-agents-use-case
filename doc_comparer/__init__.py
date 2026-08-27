"""Document Comparer — mechanism for the agents defined in agent_config.yaml.

Behaviour lives in agent_config.yaml and skills/; this package is mechanism only:

    config    load agent_config.yaml with ${VAR} substitution, validate refs
    corpus    a folder of PDFs, as pages in memory and as agent tools
    skills    the SKILL.md library, mounted per agent into the scratchpad
    renderer  live view of each stage's plan, tools and delegations
    agent     build one deep agent by role and stream a graph
    flow      the parent graph: ingest -> comparer -> writer, with a human
              review gate after each stage, checkpointed

main.py and app.py are the two user interfaces; both drive the same flow.
mermaid.py draws the graph from the same config, without running anything.
"""

from __future__ import annotations

from .agent import build_agent, run, setup_langsmith, skill_files, stream
from .config import load_config
from .corpus import Corpus, make_doc_tools
from .flow import (
    GATES, STAGES, FlowState, build_flow, file_merge, pending_review, run_flow,
    select, stage_names,
)
from .renderer import Renderer
from .skills import Skill, load_library, mount, resolve

__all__ = [
    "load_config", "Corpus", "make_doc_tools", "Renderer",
    "Skill", "load_library", "mount", "resolve",
    "build_agent", "run", "stream", "setup_langsmith", "skill_files",
    "GATES", "STAGES", "FlowState", "build_flow", "file_merge", "pending_review",
    "run_flow", "select", "stage_names",
]
