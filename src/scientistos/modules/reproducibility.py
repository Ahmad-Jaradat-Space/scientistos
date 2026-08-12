from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Iterable
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: str | Path, exclude: Iterable[str] = (".git", ".venv", "__pycache__")) -> str:
    root = Path(root)
    excluded = set(exclude)
    entries: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in excluded for part in path.parts):
            continue
        entries.append((str(path.relative_to(root)), sha256_file(path)))
    return sha256_bytes(json.dumps(entries, separators=(",", ":")).encode())


def environment_fingerprint() -> str:
    payload = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "env_keys": sorted(k for k in os.environ if k.startswith(("OMP_", "MKL_", "CUDA_"))),
    }
    try:
        payload["pip_freeze"] = subprocess.check_output(
            ["python", "-m", "pip", "freeze"], text=True, timeout=20
        ).splitlines()
    except Exception:
        payload["pip_freeze"] = []
    return sha256_bytes(json.dumps(payload, sort_keys=True).encode())
