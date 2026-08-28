#!/usr/bin/env python3
"""Document Comparer — compares the PDFs in a folder you point it at.

    pip install -e .        # once
    python apps/cli.py

It asks for the folder, runs the flow (ingest, comparer, writer) and writes
COMPARISON.md at the repo root. There are no options: everything else lives in
config.yaml and the agent directories under src/doc_comparer/agents/.
"""

from __future__ import annotations

import sys

from doc_comparer import (
    Corpus, Renderer, build_flow, load_config, run_flow, setup_langsmith, stage_names,
)
from doc_comparer.paths import REPO_ROOT

# The repo root, not apps/ — the report is the run's output, not part of the
# front end that happened to start it.
REPORT = REPO_ROOT / "COMPARISON.md"


def ask_for_corpus(cfg: dict) -> Corpus | None:
    """Ask for the document folder until we get one with readable PDFs.

    Blank input or Ctrl-C/Ctrl-D means the user is leaving.
    """
    while True:
        try:
            answer = input("Folder with the PDFs to compare (blank to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not answer:
            return None
        try:
            return Corpus(answer.strip("'\""), cfg)
        except ValueError as e:
            print(f"  {e}\n")


def main() -> int:
    try:
        cfg = load_config()
    except Exception as e:  # noqa: BLE001
        print(f"Config error: {e}", file=sys.stderr)
        return 2

    cfg["review"]["enabled"] = False   # gates are a streamlit_app.py feature

    corpus = ask_for_corpus(cfg.get("docs") or {})
    if corpus is None:
        return 0

    tracing = setup_langsmith(cfg["langsmith"])
    renderer = Renderer(cfg.get("run") or {})

    print(f"\n{'─' * 66}")
    print(f"Document Comparer · {len(corpus.docs)} documents in {corpus.folder}")
    print(f"provider  {cfg['model']['provider']}")
    print(f"flow      {' → '.join(stage_names())}")
    print(f"tracing   {tracing}")
    print(f"review    off — the terminal run is straight through (use "
          f"apps/streamlit_app.py for review gates)\n{'─' * 66}")
    print(corpus.listing())

    try:
        flow = build_flow(cfg, corpus)
        final = run_flow(flow, cfg["question"], cfg.get("run") or {}, renderer)
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"\nRun failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    print(f"\n{'─' * 66}\n{renderer.summary()}")

    # The report comes out of parent state, where the write stage left it.
    files = final.get("files") or {}
    report = files.get("/COMPARISON.md")
    if report is None:
        print(f"ERROR: /COMPARISON.md was not produced. Scratchpad had: "
              f"{', '.join(sorted(files)) or '(nothing)'}", file=sys.stderr)
        return 1

    text = report.get("content", "") if isinstance(report, dict) else str(report)
    REPORT.write_text(text, encoding="utf-8")
    print(f"Report written to {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
