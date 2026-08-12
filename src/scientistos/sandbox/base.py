from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ExecutionResult:
    command: tuple[str, ...]
    exit_code: int
    stdout: str
    stderr: str
    sandbox: str


class Sandbox(Protocol):
    def run(
        self, command: list[str], workspace: Path, timeout_seconds: int = 900
    ) -> ExecutionResult: ...
