"""LangSmith tracing, turned on from environment variables."""

from __future__ import annotations

import os


def setup_langsmith(cfg: dict) -> str:
    """Enable tracing from env vars. LangChain auto-instruments from these, so
    turning tracing on is a config change, not a code change — nothing here
    imports langsmith.

    Note: trace payloads carry tool outputs, i.e. document text, to LangSmith's
    servers. Fine for public policy PDFs; check before using private documents.
    """
    if not cfg.get("enabled"):
        os.environ["LANGSMITH_TRACING"] = "false"
        return "off (disabled in config)"
    if not os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "false"
        return "off (LANGSMITH_API_KEY not set)"
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = cfg.get("project", "doc-comparer")
    return f"on -> project {cfg.get('project')}"
