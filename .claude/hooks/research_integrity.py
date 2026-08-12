#!/usr/bin/env python3
"""Stop hook: refuse to end a session on a broken research graph.

Runs `science integrity` against every research graph in the project. Exit code 2
blocks the stop and feeds stderr back to Claude so it can repair the graph.
Silent no-op when the project holds no graph yet.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def science_cmd(project_dir: Path) -> list[str] | None:
    venv = project_dir / ".venv" / "bin" / "science"
    if venv.exists():
        return [str(venv)]
    from shutil import which

    found = which("science")
    return [found] if found else None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        payload = {}

    # Claude Code sets this when the stop was already blocked once. Honour it so a
    # graph we cannot repair does not trap the session in a loop.
    if payload.get("stop_hook_active"):
        return 0

    project_dir = Path(
        os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or Path.cwd()
    )
    graphs = sorted(project_dir.glob("*.db"))
    graphs = [g for g in graphs if not g.name.endswith(".corpus.db")]
    if not graphs:
        return 0

    cmd = science_cmd(project_dir)
    if cmd is None:
        return 0

    failures: list[str] = []
    for graph in graphs:
        proc = subprocess.run(
            [*cmd, "integrity", "--db", str(graph)],
            capture_output=True,
            text=True,
            cwd=project_dir,
        )
        if proc.returncode != 0:
            failures.append(f"--- {graph.name} ---\n{proc.stdout}{proc.stderr}".rstrip())

    if not failures:
        return 0

    print(
        "Research graph integrity check FAILED. Do not finish here.\n"
        "Every blocking finding below must be resolved by correcting the graph, "
        "never by lowering the check. Typical repairs: demote an over-promoted claim "
        "to the level its lineage actually supports, complete the evidence verification "
        "fields, attach the missing uncertainty record, or add a qualifier to a claim "
        "that has opposing evidence.\n\n" + "\n\n".join(failures),
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
