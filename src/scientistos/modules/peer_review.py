from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

from ..providers.base import ModelProvider
from ..providers.router import ModelRoute
from .review import ReviewDimension, ReviewFinding, ReviewReport


@dataclass(frozen=True)
class ReviewerConfig:
    route: ModelRoute
    dimensions: tuple[ReviewDimension, ...]


class StructuredReviewer:
    def __init__(self, provider: ModelProvider, config: ReviewerConfig):
        self.provider = provider
        self.config = config

    async def review(self, manuscript_packet: str) -> ReviewReport:
        dims = ", ".join(d.value for d in self.config.dimensions)
        system = (
            "You are an independent scientific reviewer. Review only these dimensions: "
            + dims
            + ". "
            "Do not rewrite the paper. Return STRICT JSON only with keys decision and findings. "
            "findings is an array of objects with exactly: dimension,severity,claim_or_location,problem,evidence,required_action,confidence. "
            "severity is integer 1..5 and confidence is [0,1]. Cite the manuscript packet or evidence supplied; do not invent external facts."
        )
        raw = await self.provider.complete(system=system, user=manuscript_packet, temperature=0.0)
        payload = _review_json(raw)
        findings = tuple(
            ReviewFinding(
                dimension=ReviewDimension(item["dimension"]),
                severity=int(item["severity"]),
                claim_or_location=str(item["claim_or_location"]),
                problem=str(item["problem"]),
                evidence=str(item["evidence"]),
                required_action=str(item["required_action"]),
                confidence=float(item["confidence"]),
            )
            for item in payload["findings"]
        )
        return ReviewReport(
            findings=findings,
            reviewer_model=self.config.route.name,
            reviewer_family=self.config.route.family,
            decision=str(payload["decision"]),
        )


@dataclass(frozen=True)
class ReviewPanelResult:
    reports: tuple[ReviewReport, ...]
    blocking_findings: tuple[ReviewFinding, ...]
    family_count: int


class IndependentReviewPanel:
    def __init__(self, reviewers: list[StructuredReviewer]):
        if len(reviewers) < 2:
            raise ValueError("release-level review panel requires at least two reviewers")
        families = {r.config.route.family.strip().casefold() for r in reviewers}
        if len(families) < 2:
            raise ValueError("review panel requires at least two model families")
        self.reviewers = reviewers

    async def review(self, manuscript_packet: str) -> ReviewPanelResult:
        reports = tuple(
            await asyncio.gather(*(r.review(manuscript_packet) for r in self.reviewers))
        )
        blocking: list[ReviewFinding] = []
        for report in reports:
            blocking.extend(report.blocking)
        return ReviewPanelResult(
            reports, tuple(blocking), len({r.reviewer_family for r in reports})
        )


def _review_json(raw: str) -> dict[str, object]:
    value = raw.strip()
    if value.startswith("```") and value.endswith("```"):
        lines = value.splitlines()
        value = "\n".join(lines[1:-1]).strip()
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("reviewer returned invalid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {"decision", "findings"}:
        raise ValueError("reviewer JSON must contain exactly decision and findings")
    if not isinstance(payload["findings"], list):
        raise ValueError("findings must be an array")
    required = {
        "dimension",
        "severity",
        "claim_or_location",
        "problem",
        "evidence",
        "required_action",
        "confidence",
    }
    for item in payload["findings"]:
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError("review finding JSON contract mismatch")
    return payload
