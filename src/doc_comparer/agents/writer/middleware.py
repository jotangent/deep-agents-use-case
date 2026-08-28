"""Middleware private to this agent. Currently none.

Shared middleware is applied by build(); anything listed here is added on top
and applies to this agent alone. See the deepagents middleware hooks:
before_agent, wrap_model_call, wrap_tool_call, after_agent.
"""

from __future__ import annotations

MIDDLEWARE: list = []
