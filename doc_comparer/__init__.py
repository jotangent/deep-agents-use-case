"""Document Comparer — mechanism for the agent defined in agent_config.yaml.

Behaviour lives in agent_config.yaml; this package is mechanism only:

    config    load agent_config.yaml with ${VAR} substitution
    corpus    a folder of PDFs, as pages in memory and as agent tools
    renderer  live view of the agent's plan, tools and delegations
    agent     build the deep agent and stream a run

main.py at the project root is the whole user interface.
"""

from __future__ import annotations

from .agent import build_agent, run, setup_langsmith
from .config import load_config
from .corpus import Corpus, make_doc_tools
from .renderer import Renderer

__all__ = [
    "load_config", "Corpus", "make_doc_tools",
    "Renderer", "build_agent", "run", "setup_langsmith",
]
