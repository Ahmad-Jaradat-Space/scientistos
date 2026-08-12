from __future__ import annotations

from dataclasses import dataclass

from ..models import EvidenceLevel


@dataclass(frozen=True)
class UncertaintyEnvelope:
    evidence_level: EvidenceLevel
    confidence: float
    lower_bound: float | None = None
    upper_bound: float | None = None
    caveats: tuple[str, ...] = ()


def propagate(envelopes: list[UncertaintyEnvelope]) -> UncertaintyEnvelope:
    """Conservative synthesis: weakest evidence class and confidence dominate."""
    if not envelopes:
        return UncertaintyEnvelope(EvidenceLevel.E0, 0.0, caveats=("no supporting envelopes",))
    weakest = min(envelopes, key=lambda e: e.evidence_level.rank).evidence_level
    confidence = min(e.confidence for e in envelopes)
    lowers = [e.lower_bound for e in envelopes if e.lower_bound is not None]
    uppers = [e.upper_bound for e in envelopes if e.upper_bound is not None]
    caveats = tuple(dict.fromkeys(c for e in envelopes for c in e.caveats))
    return UncertaintyEnvelope(
        evidence_level=weakest,
        confidence=confidence,
        lower_bound=min(lowers) if lowers else None,
        upper_bound=max(uppers) if uppers else None,
        caveats=caveats,
    )
