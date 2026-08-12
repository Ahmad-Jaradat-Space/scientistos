from __future__ import annotations

from dataclasses import dataclass

from ..models import FigureSpec


@dataclass(frozen=True)
class FigureAudit:
    passed: bool
    issues: tuple[str, ...]


def audit_figure_spec(spec: FigureSpec) -> FigureAudit:
    issues: list[str] = []
    if not spec.claim_ids:
        issues.append("figure is not tied to a scientific claim")
    if not spec.data_result_ids:
        issues.append("figure has no declared result provenance")
    if not spec.caption_requirements:
        issues.append("caption requirements are empty")
    if not spec.accessibility.get("grayscale_safe", False):
        issues.append("grayscale-safe encoding is not required")
    if not spec.accessibility.get("colorblind_safe", False):
        issues.append("colorblind-safe encoding is not required")
    return FigureAudit(passed=not issues, issues=tuple(issues))
