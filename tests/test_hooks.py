"""The hooks are the only non-advisory part of the agent integration, so they need tests.

A guard that blocks too much makes the repo unusable; one that blocks too little lets an
agent write to the research graph behind the engine's back.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parent.parent / ".claude" / "hooks"
GUARD = HOOKS / "research_tool_guard.py"
LOGGER = HOOKS / "research_tool_log.py"


def run(hook: Path, payload: dict, cwd=None):
    return subprocess.run(
        [sys.executable, str(hook)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def bash(command: str) -> dict:
    return {"tool_name": "Bash", "tool_input": {"command": command}}


BLOCKED = [
    "sqlite3 research.db 'select * from nodes'",
    "sqlite3 ./research.db .dump",
    ".venv/bin/python -c \"import sqlite3; sqlite3.connect('research.db')\"",
    "sqlite3 /tmp/other.db 'update nodes set payload=1'",
]

ALLOWED = [
    ".venv/bin/science status",
    ".venv/bin/science integrity --db research.db",
    ".venv/bin/python -c \"from scientistos.engine import ResearchEngine; ResearchEngine('research.db')\"",
    "sqlite3 research.corpus.db 'select 1'",  # the corpus holds no claims or provenance
    "sqlite3 --version",
    "ls *.db",
    "grep -rn sqlite3 src/",
]


@pytest.mark.parametrize("command", BLOCKED)
def test_raw_sql_against_the_graph_is_blocked(command):
    result = run(GUARD, bash(command))
    assert result.returncode == 2, f"should have blocked: {command}"
    assert "MCP tools" in result.stderr


@pytest.mark.parametrize("command", ALLOWED)
def test_supported_routes_are_not_blocked(command):
    assert run(GUARD, bash(command)).returncode == 0, f"should have allowed: {command}"


def test_guard_ignores_other_tools():
    assert (
        run(GUARD, {"tool_name": "Read", "tool_input": {"file_path": "research.db"}}).returncode
        == 0
    )


def test_guard_survives_malformed_input():
    result = subprocess.run(
        [sys.executable, str(GUARD)], input="not json", capture_output=True, text=True
    )
    assert result.returncode == 0


def test_logger_records_skill_and_mcp_use(tmp_path):
    (tmp_path / ".claude").mkdir()
    for payload in (
        {"tool_name": "Skill", "tool_input": {"skill": "research-graph"}, "cwd": str(tmp_path)},
        {
            "tool_name": "mcp__scientistos__register_claim",
            "tool_input": {"statement": "X is associated with Y"},
            "cwd": str(tmp_path),
            "session_id": "abcdef123456",
        },
    ):
        assert run(LOGGER, payload, cwd=tmp_path).returncode == 0

    lines = (tmp_path / ".claude" / "research-tool-use.log").read_text().strip().splitlines()
    assert len(lines) == 2
    assert "skill:research-graph" in lines[0]
    assert "mcp:register_claim" in lines[1]
    assert "X is associated with Y" in lines[1]


def test_logger_ignores_unrelated_tools(tmp_path):
    run(
        LOGGER,
        {"tool_name": "Bash", "tool_input": {"command": "ls"}, "cwd": str(tmp_path)},
        cwd=tmp_path,
    )
    assert not (tmp_path / ".claude" / "research-tool-use.log").exists()
