"""Shared test doubles. No model, no Databricks, no Azure, no network.

`Scripted` replays a fixed list of AIMessages, which is what lets every test in
this suite drive the REAL graph — the real deep agents, the real middleware, the
real reducers — with nothing faked but the model's replies.
"""

from __future__ import annotations

from typing import List

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class Scripted(BaseChatModel):
    """Replays a fixed list of AIMessages, ignoring input."""

    script: List[AIMessage] = []
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
        msg = self.script[min(self.i, len(self.script) - 1)]
        object.__setattr__(self, "i", self.i + 1)
        return ChatResult(generations=[ChatGeneration(message=msg)])


class Capturing(Scripted):
    """Scripted, but records the system prompt of every agent it is asked to
    speak for — including subagents, which get their own."""

    prompts: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
        self.prompts.append(str(messages[0].content) if messages else "")
        return super()._generate(messages, stop, run_manager, **kw)


class Conversations(Capturing):
    """Capturing, plus the whole message list of every turn it is asked for.

    Capturing keeps messages[0], the system prompt. The revision prompt is
    prepended to the *task* prompt, which arrives as the human message, so the
    gate tests need the rest of the conversation too.
    """

    turns: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kw):  # noqa: ANN001
        self.turns.append([str(m.content) for m in messages])
        return super()._generate(messages, stop, run_manager, **kw)


class Binding(Capturing):
    """Capturing, plus the set of tool names bound for every agent it speaks for.

    A subagent's tools are never on the parent's compiled graph — deepagents
    binds them when it builds the subagent — so watching the bind is the only
    way to see what `doc-analyst` actually inherited.
    """

    bound: list = []

    def bind_tools(self, tools, **kw):  # noqa: ANN001
        self.bound.append({getattr(t, "name", str(t)) for t in tools})
        return self


def call(name: str, args: dict, id_: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args,
                                              "id": id_, "type": "tool_call"}])


def f(content: str) -> dict:
    """A FileData entry as deepagents writes one."""
    return {"content": content, "encoding": "utf-8"}


def comparer_script() -> list:
    """A comparer that produces its four contracted outputs, plus one scratch
    file that its `writes` globs do NOT claim."""
    return [
        call("write_todos", {"todos": [{"content": "Survey", "status": "in_progress"}]}, "1"),
        call("list_documents", {}, "2"),
        call("write_file", {"file_path": "/survey.md", "content": "alpha p.1"}, "3"),
        call("write_file", {"file_path": "/questions.md", "content": "Q1?"}, "4"),
        call("write_file", {"file_path": "/notes/alpha.md", "content": "alpha notes"}, "5"),
        call("write_file", {"file_path": "/handoff.md", "content": "## Open disputes\nnone"}, "6"),
        call("write_file", {"file_path": "/scratch.md", "content": "not contracted"}, "7"),
        AIMessage(content="Survey, questions, notes and handoff written."),
    ]


def writer_script() -> list:
    return [
        call("write_file", {"file_path": "/COMPARISON.md",
                            "content": "# Comparison: alpha vs beta\nEvidence: alpha p.1"}, "8"),
        AIMessage(content="Done. /COMPARISON.md written."),
    ]


def models(writer=None) -> dict:
    return {"comparer": Scripted(script=comparer_script()),
            "writer": writer if writer is not None else Scripted(script=writer_script())}


def text_corpus(folder, docs: dict) -> "Corpus":
    """A real Corpus whose page text is set by hand.

    `blank_corpus` writes PDFs with no extractable text, which is all the flow
    tests need. A tool that searches page text needs KNOWN text, and writing it
    into a PDF only to extract it back would test pypdf rather than the tool.
    Everything else — resolve(), the docs mapping — is the real thing.
    """
    from doc_comparer.corpus import Corpus

    c = Corpus(blank_corpus(folder, tuple((n, len(p)) for n, p in docs.items())), {})
    c.docs = {n: list(p) for n, p in docs.items()}
    return c


def blank_corpus(folder, docs=(("alpha", 2), ("beta", 3))):
    """Write blank PDFs into `folder`. The flow tests never read the text — a
    scripted model drives every tool call — so page count is all a corpus has
    to supply."""
    from pypdf import PdfWriter

    for name, pages in docs:
        w = PdfWriter()
        for _ in range(pages):
            w.add_blank_page(200, 200)
        with open(folder / f"{name}.pdf", "wb") as fh:
            w.write(fh)
    return folder
