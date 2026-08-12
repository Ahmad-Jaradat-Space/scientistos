from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .review_v05 import CalibratedPeerReview, PeerReviewOrchestrator
from .security import wrap_untrusted_evidence


class ClaimRetriever(Protocol):
    async def retrieve(self, query: str, *, limit: int = 6, **kwargs): ...


@dataclass(frozen=True)
class ReviewGroundingReport:
    review: CalibratedPeerReview
    retrieved_by_claim: Mapping[str, tuple[str, ...]]
    source_count: int


class GroundedPeerReview:
    """Claim-centered review augmented by targeted contradictory/limitation retrieval.

    This mirrors the strongest lesson from grounded-review systems: reviewers should not rely on a
    generic context dump. Each load-bearing claim gets a targeted external-evidence query, and only
    the retrieved original evidence is exposed to the review panel.
    """

    def __init__(self, reviewer: PeerReviewOrchestrator, retriever: ClaimRetriever):
        self.reviewer = reviewer
        self.retriever = retriever

    async def review(
        self,
        *,
        claims: Mapping[str, str],
        evidence_packet: Mapping[str, str],
        methods_packet: str = "",
        figures_packet: Mapping[str, str] | None = None,
        claim_importance: Mapping[str, float] | None = None,
        per_claim_limit: int = 5,
    ) -> ReviewGroundingReport:
        augmented = dict(evidence_packet)
        retrieved: dict[str, tuple[str, ...]] = {}
        for cid, claim in claims.items():
            query = f"Find direct evidence relevant to testing, contradicting, limiting, or qualifying this scientific claim: {claim}"
            result = await self.retriever.retrieve(query, limit=per_claim_limit)
            ids = []
            for hit in result.hits:
                e = hit.element
                key = f"external:{cid}:{e.element_id}"
                augmented[key] = (
                    f"claim={cid}; source={e.source_id}; locator={e.locator}; modality={e.modality.value}; "
                    + wrap_untrusted_evidence(e.text)
                )
                ids.append(key)
            retrieved[cid] = tuple(ids)
        review = await self.reviewer.review(
            claims=claims,
            evidence_packet=augmented,
            methods_packet=methods_packet,
            figures_packet=figures_packet,
            claim_importance=claim_importance,
        )
        return ReviewGroundingReport(
            review, retrieved, len({x for xs in retrieved.values() for x in xs})
        )
