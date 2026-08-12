from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .novelty import PriorArtCandidate, PriorArtRelation, assess_novelty


class ContributionFacet(StrEnum):
    QUESTION = "question"
    METHOD = "method"
    DATASET = "dataset"
    THEORY = "theory"
    EMPIRICAL_RESULT = "empirical_result"
    APPLICATION = "application"
    COMBINATION = "combination"


@dataclass(frozen=True)
class ContributionClaim:
    statement: str
    facets: tuple[ContributionFacet, ...]
    required_differences: tuple[str, ...] = ()


@dataclass(frozen=True)
class PriorArtEdge:
    source_id: str
    relation: PriorArtRelation
    facets: tuple[ContributionFacet, ...]
    similarity: float
    difference: str
    verified: bool
    evidence_locator: str | None = None


@dataclass
class PriorArtGraph:
    contribution: ContributionClaim
    edges: list[PriorArtEdge] = field(default_factory=list)

    def add(self, edge: PriorArtEdge) -> None:
        if not 0.0 <= edge.similarity <= 1.0:
            raise ValueError("prior-art similarity must be in [0,1]")
        self.edges.append(edge)

    def facet_coverage(self) -> dict[ContributionFacet, int]:
        return {
            facet: sum(1 for edge in self.edges if edge.verified and facet in edge.facets)
            for facet in self.contribution.facets
        }

    def missing_facets(self) -> tuple[ContributionFacet, ...]:
        coverage = self.facet_coverage()
        return tuple(f for f in self.contribution.facets if coverage.get(f, 0) == 0)

    def assess(self, search_coverage: float):
        candidates = [
            PriorArtCandidate(
                source_id=e.source_id,
                relation=e.relation,
                similarity=e.similarity,
                difference=e.difference,
                verified=e.verified,
            )
            for e in self.edges
        ]
        base = assess_novelty(candidates, search_coverage)
        missing = self.missing_facets()
        weaknesses = list(base.weaknesses)
        if missing:
            weaknesses.append(
                "no verified prior-art coverage for contribution facets: "
                + ", ".join(f.value for f in missing)
            )
        # Facet blindness lowers confidence but does not manufacture an exact precedent.
        facet_fraction = (
            1.0
            if not self.contribution.facets
            else 1.0 - len(missing) / len(self.contribution.facets)
        )
        return {
            "score": min(base.score, facet_fraction),
            "confidence": min(base.confidence, facet_fraction),
            "exact_precedent_found": base.exact_precedent_found,
            "nearest": base.nearest,
            "weaknesses": tuple(weaknesses),
            "facet_coverage": self.facet_coverage(),
        }
