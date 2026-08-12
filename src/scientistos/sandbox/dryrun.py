from __future__ import annotations

from pathlib import Path

from .base import ExecutionResult


class DryRunSandbox:
    def run(
        self, command: list[str], workspace: Path, timeout_seconds: int = 900
    ) -> ExecutionResult:
        del workspace, timeout_seconds
        return ExecutionResult(tuple(command), 0, "dry-run", "", "dry-run")
