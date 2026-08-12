#!/usr/bin/env python3
"""PostToolUse hook: record every skill load and graph tool call.

Claude Code decides for itself whether to load a skill, so "did it actually use it?"
is otherwise only answerable by digging through a transcript. This writes an append-only
audit line per use, which is also the honest record of how a conclusion was reached.

Log: .claude/research-tool-use.log (gitignored). Read it with:
    tail .claude/research-tool-use.log
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_NAME = "research-tool-use.log"


def describe(tool: str, tool_input: dict) -> str:
    if tool == "Skill":
        return f"skill:{tool_input.get('skill', '?')}"
    if tool.startswith("mcp__scientistos__"):
        name = tool.removeprefix("mcp__scientistos__")
        detail = tool_input.get("statement") or tool_input.get("question") or tool_input.get("node_id") or ""
        return f"mcp:{name}" + (f" ({str(detail)[:60]})" if detail else "")
    return tool


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0

    tool = str(payload.get("tool_name") or "")
    if tool != "Skill" and not tool.startswith("mcp__scientistos__"):
        return 0

    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or Path.cwd())
    log = project / ".claude" / LOG_NAME
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    session = str(payload.get("session_id") or "-")[:8]
    line = f"{stamp} {session} {describe(tool, payload.get('tool_input') or {})}\n"

    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        # Never fail a tool call because the audit log could not be written.
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
