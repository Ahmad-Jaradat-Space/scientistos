from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .reproducibility import sha256_file


@dataclass(frozen=True)
class FigureArtifactManifest:
    figure_spec_id: str
    artifact_path: str
    artifact_sha256: str
    generation_code_sha256: str | None
    data_sha256: dict[str, str]
    editable: bool
    format: str


def manifest_figure_artifact(
    figure_spec_id: str,
    artifact: str | Path,
    *,
    generation_code: str | Path | None = None,
    data_files: list[str | Path] | None = None,
) -> FigureArtifactManifest:
    artifact = Path(artifact)
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    fmt = artifact.suffix.lower().lstrip(".")
    data_sha = {str(Path(p)): sha256_file(p) for p in (data_files or [])}
    return FigureArtifactManifest(
        figure_spec_id=figure_spec_id,
        artifact_path=str(artifact),
        artifact_sha256=sha256_file(artifact),
        generation_code_sha256=(sha256_file(generation_code) if generation_code else None),
        data_sha256=data_sha,
        editable=fmt in {"svg", "pdf"},
        format=fmt,
    )


@dataclass(frozen=True)
class SVGSecurityAudit:
    passed: bool
    issues: tuple[str, ...]


def audit_svg_security(path: str | Path) -> SVGSecurityAudit:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    issues: list[str] = []
    if re.search(r"<\s*script\b", text, re.I):
        issues.append("SVG contains a script element")
    if re.search(
        r"(?:href|xlink:href)\s*=\s*[\"'](?:https?:|javascript:|data:text/html)", text, re.I
    ):
        issues.append("SVG contains an active/external href")
    if re.search(r"<\s*foreignObject\b", text, re.I):
        issues.append("SVG contains foreignObject content")
    return SVGSecurityAudit(not issues, tuple(issues))
