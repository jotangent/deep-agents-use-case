"""Renderer — watching the agent think.

Streamed with stream_mode=["updates","values"], subgraphs=True, which yields
(namespace, mode, payload). The plan comes from the `todos` state key,
scratchpad lines from `files`, and indent depth from the namespace — so
indented lines are literally work inside a subagent's isolated context.

Since the agents became nodes of a parent flow the namespace gained a level:
ns[0] is now the stage ("compare:<uuid>"), and a subagent sits one deeper at
("compare", "tools"). Indenting by len(ns)-1 keeps nesting reading exactly as
it did when there was one agent at the root.
"""

from __future__ import annotations

import sys

from ..harness.skills import is_mounted

MARKS = {"pending": "○", "in_progress": "◐", "completed": "●"}
SCRATCH = {"ls", "read_file", "write_file", "edit_file", "glob", "grep", "delete"}


class Renderer:
    def __init__(self, cfg: dict, out=None):
        self.on = cfg.get("show_thinking", True)
        self.limit = cfg.get("truncate", 200)
        # A front end that paints the plan itself (the Streamlit app refreshes it in place
        # rather than reprinting it) sets this False. last_todos still updates.
        self.show_plan = cfg.get("show_plan", True)
        # Resolved per call, not bound at definition time — a default of
        # `sys.stdout` would capture the original stream and ignore any later
        # redirection (which is exactly what breaks under pytest's capsys).
        self.out = out
        self._explicit_out = out is not None
        self.last_todos = None
        self.delegations: dict[str, str] = {}
        self.seen: set[str] = set()
        self.stats = {"tools": 0, "delegations": 0, "errors": 0}
        self.stage: str | None = None

    def _p(self, s=""):
        print(s, file=self.out if self._explicit_out else sys.stdout, flush=True)

    def _clip(self, v):
        s = " ".join(str(v).split())
        return s if len(s) <= self.limit else s[:self.limit] + "…"

    def handle(self, ns: tuple, chunk: dict):
        if not self.on or not isinstance(chunk, dict):
            return
        # ns[0] is "<stage>:<uuid>" — the uuid changes per invocation, so the
        # banner keys on the stage name alone and fires once per stage.
        if ns and (stage := ns[0].split(":")[0]) != self.stage:
            self.stage = stage
            self._p(f"\n━━ {stage.upper()} {'━' * max(60 - len(stage), 3)}")
        pad = "  │ " * max(len(ns) - 1, 0)
        for payload in chunk.values():
            if not isinstance(payload, dict):
                continue
            todos = payload.get("todos")
            if todos is not None and todos != self.last_todos:
                self.last_todos = list(todos)
                if self.show_plan:
                    self._p(f"\n{pad}┌ PLAN {'─' * 55}")
                    for t in todos:
                        st = t.get("status", "pending") if isinstance(t, dict) else "pending"
                        txt = t.get("content", "") if isinstance(t, dict) else t
                        self._p(f"{pad}│ {MARKS.get(st, '·')} {txt}")
                    self._p(f"{pad}└{'─' * 61}\n")
            for path in payload.get("files") or {}:
                if is_mounted(path):
                    continue  # a mounted skill is an input, not the agent's work
                verb = "updated" if path in self.seen else "created"
                self.seen.add(path)
                self._p(f"{pad}  ▤ scratchpad {verb} {path}")
            for m in payload.get("messages") or []:
                self._msg(m, pad)

    def _msg(self, m, pad):
        calls = getattr(m, "tool_calls", None) or []
        for call in calls:
            name, args = call.get("name", "?"), call.get("args", {}) or {}
            if name == "task":
                sub = str(args.get("subagent_type") or args.get("subagent") or "subagent")
                self.stats["delegations"] += 1
                self.delegations[call.get("id", "")] = sub
                self._p(f"\n{pad}  ⇗ DELEGATE → {sub}")
                if desc := args.get("description"):
                    self._p(f"{pad}  │ {self._clip(desc)}")
                continue
            self.stats["tools"] += 1
            if name == "write_todos":
                continue  # shown as the PLAN panel instead
            icon = "▤" if name in SCRATCH else "◆"
            rendered = ", ".join(f"{k}={self._clip(v)}" for k, v in args.items())
            self._p(f"{pad}  {icon} {name}({rendered})")
        if calls:
            return

        content = getattr(m, "content", "")
        text = content if isinstance(content, str) else str(content)
        kind = getattr(m, "type", None)
        if kind == "tool":
            name = getattr(m, "name", "?")
            if name == "write_todos":
                return
            if text.strip().startswith("ERROR:"):
                self.stats["errors"] += 1
                self._p(f"{pad}    ✗ {name}: {self._clip(text)}")
            elif name == "task":
                sub = self.delegations.pop(getattr(m, "tool_call_id", ""), "subagent")
                self._p(f"{pad}  ⇙ returned from {sub} ({len(text)} chars)")
            else:
                self._p(f"{pad}    ↳ {text.count(chr(10)) + 1} lines · {self._clip(text)}")
        elif kind == "ai" and text:
            self._p(f"{pad}  💭 {self._clip(text)}")

    def summary(self) -> str:
        s = self.stats
        return (f"{s['tools']} tool calls, {s['delegations']} delegations, "
                f"{len(self.seen)} scratchpad files, {s['errors']} tool errors")
