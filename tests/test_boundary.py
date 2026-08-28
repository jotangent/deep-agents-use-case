"""The framework/app boundary. No model, no provider, no network.

    pytest -q tests/test_boundary.py

This repo is a pattern, not a product. The claim it makes is that six modules
survive a change of domain untouched — you copy them into a new project and
write your own resource class, your own flow and your own agents. A domain word
anywhere in those six is that claim quietly breaking.
"""

from __future__ import annotations

import re

import pytest

from doc_comparer.config import PACKAGE_DIR

FRAMEWORK = ["config.py", "model.py", "skills.py", "agent.py", "nodes.py",
             "renderer.py"]

DOMAIN = ["corpus", "document", "pdf", "page", "comparer", "writer", "analyst"]


@pytest.mark.parametrize("module", FRAMEWORK)
def test_framework_names_no_domain(module):
    """This repo is a pattern. The six framework modules must survive a change
    of domain — if this fails, something app-specific leaked into the reusable
    half."""
    text = (PACKAGE_DIR / module).read_text(encoding="utf-8")
    # Comments and docstrings count: a comment that explains the reusable half
    # in terms of PDFs is as much a leak as a parameter named `corpus`.
    found = sorted({m.group(0).lower() for m in
                    re.finditer(rf"\b({'|'.join(DOMAIN)})s?\b", text, re.I)})
    assert not found, f"{module} names the domain: {', '.join(found)}"


def test_the_framework_is_exactly_six_modules():
    """Nine .py files in the package: the six above, plus corpus.py and flow.py
    on the app side, plus __init__.py."""
    assert sorted(p.name for p in PACKAGE_DIR.glob("*.py")) == \
        sorted([*FRAMEWORK, "corpus.py", "flow.py", "__init__.py"])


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
