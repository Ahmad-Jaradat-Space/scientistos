from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class PriorArtRelation(StrEnum):
    EXACT = "exact"
    NEAR = "near"
    COMPONENT = "component"
    CONCEPTUAL = "conceptual"
    CONTRADICTORY = "contradictory"


@dataclass(frozen=True)
class PriorArtCandidate:
    source_id: str
    relation: PriorArtRelation
    similarity: float
    difference: str
    verified: bool


@dataclass(frozen=True)
class NoveltyAssessment:
    score: float
    confidence: float
    exact_precedent_found: bool
    nearest: tuple[PriorArtCandidate, ...]
    weaknesses: tuple[str, ...]


def assess_novelty(
    candidates: list[PriorArtCandidate], search_coverage: float
) -> NoveltyAssessment:
    """Conservative novelty score from verified prior-art relations.

    The score is intentionally bounded by search coverage. No search can prove global novelty.
    """
    verified = [c for c in candidates if c.verified]
    exact = any(c.relation == PriorArtRelation.EXACT and c.similarity >= 0.85 for c in verified)
    nearest = tuple(sorted(verified, key=lambda c: c.similarity, reverse=True)[:5])
    max_similarity = nearest[0].similarity if nearest else 0.0
    raw = 0.0 if exact else max(0.0, 1.0 - max_similarity)
    score = min(raw, max(0.0, min(1.0, search_coverage)))
    weaknesses: list[str] = []
    if search_coverage < 0.7:
        weaknesses.append("literature search coverage is insufficient for a strong novelty claim")
    if any(c.relation == PriorArtRelation.NEAR and c.similarity > 0.75 for c in verified):
        weaknesses.append("a close prior-art candidate materially narrows the novelty claim")
    return NoveltyAssessment(
        score=score,
        confidence=min(search_coverage, 0.95),
        exact_precedent_found=exact,
        nearest=nearest,
        weaknesses=tuple(weaknesses),
    )
