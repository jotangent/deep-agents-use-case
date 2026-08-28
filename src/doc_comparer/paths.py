"""Where things are on disk — resolved once, from this file's own location.

Every ``__file__``-relative constant in the project comes from here. They are in
one place because they are the constants that break silently: a wrong parent
count does not raise at import time, it just resolves to a directory that is not
there, and the failure surfaces as a missing config or a report written into the
wrong folder.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent          # src/doc_comparer
REPO_ROOT = PACKAGE_DIR.parent.parent                  # repo/
CONFIG_PATH = REPO_ROOT / "config.yaml"
ENV_PATH = REPO_ROOT / ".env"
AGENTS_DIR = PACKAGE_DIR / "agents"
SHARED_SKILLS_DIR = PACKAGE_DIR / "shared" / "skills"
