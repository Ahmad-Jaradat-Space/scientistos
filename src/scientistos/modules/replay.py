from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

from ..models import RunManifest
from .reproducibility import sha256_file


@dataclass(frozen=True)
class ReplayArtifact:
    archive_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class ReplayPackageManifest:
    schema: str
    run_manifest_id: str
    experiment_id: str
    command: tuple[str, ...]
    code_digest: str
    environment_digest: str
    artifacts: tuple[ReplayArtifact, ...]
    source_run_manifest: dict[str, object]

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def build_replay_package(
    run: RunManifest,
    *,
    workspace: str | Path,
    include_paths: list[str],
    output_zip: str | Path,
) -> ReplayPackageManifest:
    """Create a content-addressed replay package from an explicit allowlist.

    The caller decides which code/data files may be redistributed. ScientistOS never recursively
    archives an arbitrary workspace because research trees can contain secrets, large files, or
    licensed data.
    """
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    artifacts: list[ReplayArtifact] = []
    resolved: list[tuple[Path, str]] = []
    for relative in include_paths:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"invalid replay package path: {relative}")
        normalized = Path(relative).as_posix().lstrip("/")
        if normalized.startswith("../") or normalized in {"", "."}:
            raise ValueError(f"unsafe replay archive path: {relative}")
        resolved.append((path, normalized))
        artifacts.append(ReplayArtifact(normalized, sha256_file(path), path.stat().st_size))
    artifacts.sort(key=lambda a: a.archive_path)
    manifest = ReplayPackageManifest(
        schema="scientistos-replay/1",
        run_manifest_id=run.id,
        experiment_id=run.experiment_id,
        command=tuple(run.command),
        code_digest=run.code_digest,
        environment_digest=run.environment_digest,
        artifacts=tuple(artifacts),
        source_run_manifest=run.model_dump(mode="json"),
    )
    out = Path(output_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, relative in sorted(resolved, key=lambda x: x[1]):
            archive.write(path, f"artifacts/{relative}")
        archive.writestr(
            "replay_manifest.json",
            json.dumps(asdict(manifest), indent=2, sort_keys=True, default=str) + "\n",
        )
        archive.writestr("replay_manifest.sha256", manifest.digest + "\n")
    return manifest


def verify_replay_package(path: str | Path) -> tuple[bool, tuple[str, ...]]:
    issues: list[str] = []
    with zipfile.ZipFile(path, "r") as archive:
        names = set(archive.namelist())
        if "replay_manifest.json" not in names or "replay_manifest.sha256" not in names:
            return False, ("replay manifest is missing",)
        raw = archive.read("replay_manifest.json")
        expected = archive.read("replay_manifest.sha256").decode().strip()
        payload = json.loads(raw)
        # Digest is over the semantic manifest object, independent of pretty-print whitespace.
        actual = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode()
        ).hexdigest()
        if actual != expected:
            issues.append("replay manifest digest mismatch")
        for item in payload.get("artifacts", []):
            name = f"artifacts/{item['archive_path']}"
            if name not in names:
                issues.append(f"missing replay artifact: {item['archive_path']}")
                continue
            digest = hashlib.sha256(archive.read(name)).hexdigest()
            if digest != item["sha256"]:
                issues.append(f"replay artifact digest mismatch: {item['archive_path']}")
    return not issues, tuple(issues)
