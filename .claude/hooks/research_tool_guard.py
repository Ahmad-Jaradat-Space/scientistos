#!/usr/bin/env python3
"""PreToolUse hook: keep the research graph behind its validated interfaces.

Raw SQL against research.db bypasses every contract the engine enforces, including the
evidence-ladder checks in ResearchEngine._validate_claim_evidence and the hash-chained
event log. An agent that reaches for `sqlite3 research.db` gets the right answer for a
read and silently corrupts the provenance guarantees on a write.

This blocks that one route and names the supported ones. It deliberately does NOT block
`ResearchEngine` or `GraphStore` use from Python, because those go through the contracts.
"""

from __future__ import annotations

import json
import re
import sys

# `sqlite3 foo.db`, `python -c "import sqlite3 ... research.db"`, `.read`, etc.
SQLITE = re.compile(r"\bsqlite3?\b", re.IGNORECASE)
GRAPH_DB = re.compile(r"[\w./-]*\.db\b")
CORPUS_DB = re.compile(r"[\w./-]*\.corpus\.db\b")

GUIDANCE = """Direct SQL against the research graph is blocked.

Raw sqlite3 bypasses the evidence-ladder contracts and the hash-chained provenance log,
so a write made this way is unauditable and a read gives you numbers no gate has checked.

Use one of these instead:
  - the scientistos MCP tools (research_status, research_list_nodes, add_evidence,
    register_claim, research_impact, research_integrity, ...) for anything typed
  - `.venv/bin/science status | dump | integrity | impact` for reporting
  - `.venv/bin/python` with ResearchEngine or GraphStore when you need the Python API

If you genuinely need raw SQL for a schema investigation, say so and ask the user first."""


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0

    if payload.get("tool_name") != "Bash":
        return 0

    command = str((payload.get("tool_input") or {}).get("command") or "")
    if not SQLITE.search(command):
        return 0

    # Only guard the research graph itself. The FTS corpus holds no claims or provenance.
    targets = [m for m in GRAPH_DB.findall(command) if not CORPUS_DB.fullmatch(m)]
    if not targets:
        return 0

    print(GUIDANCE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
