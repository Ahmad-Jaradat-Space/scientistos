from __future__ import annotations

import subprocess
from pathlib import Path

from .base import ExecutionResult


class DockerSandbox:
    """Container execution with network disabled and conservative process/resource caps."""

    def __init__(self, image: str = "python:3.12-slim", memory: str = "4g", cpus: str = "2"):
        self.image = image
        self.memory = memory
        self.cpus = cpus

    def run(
        self, command: list[str], workspace: Path, timeout_seconds: int = 900
    ) -> ExecutionResult:
        workspace = workspace.resolve()
        docker_command = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=256",
            f"--memory={self.memory}",
            f"--cpus={self.cpus}",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=512m",
            "-v",
            f"{workspace}:/workspace:rw",
            "-w",
            "/workspace",
            self.image,
            *command,
        ]
        completed = subprocess.run(
            docker_command,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        return ExecutionResult(
            command=tuple(command),
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            sandbox=f"docker:{self.image}",
        )
