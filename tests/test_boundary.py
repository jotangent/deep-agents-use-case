"""The framework/app boundary. No model, no provider, no network.

    pytest -q tests/test_boundary.py

This repo is a pattern, not a product. The claim it makes is that five modules
survive a change of domain untouched — you copy them into a new project and
write your own resource class, your own graph and your own agents. A domain word
anywhere in those five is that claim quietly breaking.

`graph.py` is deliberately not one of them: its lower half is the application,
and the framework half above the banner is guarded by its own test below.
"""

from __future__ import annotations

import re

import pytest

from doc_comparer.config import PACKAGE_DIR

FRAMEWORK = ["config.py", "model.py", "skills.py", "agent.py", "renderer.py"]

# graph.py is two halves with a banner between them. Everything above the app
# banner is framework and must stay domain-free; below it is this application.
APP_BANNER = "# ═══ app ═"

DOMAIN = ["corpus", "document", "pdf", "page", "comparer", "writer", "analyst"]


@pytest.mark.parametrize("module", FRAMEWORK)
def test_framework_names_no_domain(module):
    """This repo is a pattern. The five framework modules must survive a change
    of domain — if this fails, something app-specific leaked into the reusable
    half."""
    text = (PACKAGE_DIR / module).read_text(encoding="utf-8")
    # Comments and docstrings count: a comment that explains the reusable half
    # in terms of PDFs is as much a leak as a parameter named `corpus`.
    found = sorted({m.group(0).lower() for m in
                    re.finditer(rf"\b({'|'.join(DOMAIN)})s?\b", text, re.I)})
    assert not found, f"{module} names the domain: {', '.join(found)}"


def test_the_framework_is_exactly_five_modules():
    """Eight .py files in the package: the five above, plus corpus.py and
    graph.py on the app side, plus __init__.py."""
    assert sorted(p.name for p in PACKAGE_DIR.glob("*.py")) == \
        sorted([*FRAMEWORK, "corpus.py", "graph.py", "__init__.py"])


def test_the_framework_half_of_graph_names_no_domain():
    """graph.py holds both halves, so the boundary runs through the file rather
    than around it. Everything above the app banner — FlowState, the reducers,
    deep_node, the gates, streaming — is what you copy with the other five, and
    a domain word up there is the same leak as one in agent.py."""
    text = (PACKAGE_DIR / "graph.py").read_text(encoding="utf-8")
    head, banner, _ = text.partition(APP_BANNER)
    assert banner, "graph.py has lost its app banner — the halves are unmarked"
    found = sorted({m.group(0).lower() for m in
                    re.finditer(rf"\b({'|'.join(DOMAIN)})s?\b", head, re.I)})
    assert not found, f"the framework half of graph.py names the domain: {found}"


def test_the_package_re_exports_nothing():
    """`__init__.py` is a docstring and nothing else. Every caller imports from
    the module that owns the thing, which keeps the split visible at the import
    line. Checked as source, not as attributes: importing a submodule binds its
    name on the package either way."""
    lines = [ln for ln in (PACKAGE_DIR / "__init__.py").read_text(
        encoding="utf-8").splitlines() if ln.strip()]
    assert not [ln for ln in lines
                if ln.startswith(("import ", "from ", "__all__"))]


def test_no_agent_package_imports_on_import():
    """An agents/*/__init__.py is a one-line docstring. Importing the package
    must not drag in a tools module, and through it langchain."""
    for init in [*PACKAGE_DIR.glob("agents/*/__init__.py"),
                 *PACKAGE_DIR.glob("agents/*/subagents/*/__init__.py")]:
        for line in init.read_text(encoding="utf-8").splitlines():
            assert not line.startswith(("import ", "from ")), init


def test_the_resource_class_does_not_import_langchain():
    """corpus.py is a plain reader — no @tool, no langchain. Each agent wraps
    it in its own tools.py, with docstrings tuned to that agent's job."""
    text = (PACKAGE_DIR / "corpus.py").read_text(encoding="utf-8")
    assert "langchain" not in text
    assert "@tool" not in text


def test_there_is_exactly_one_create_deep_agent_call():
    """Every agent is assembled by the same function, from data. A second call
    site is a second way to build an agent, and they drift."""
    hits = [p.name for p in PACKAGE_DIR.rglob("*.py")
            if "create_deep_agent" in p.read_text(encoding="utf-8")]
    assert hits == ["agent.py"]
