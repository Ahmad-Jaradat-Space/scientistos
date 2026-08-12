from __future__ import annotations

from dataclasses import dataclass

from .models import ClaimRecord, ClaimType, EvidenceLevel


@dataclass(frozen=True)
class ClaimPolicy:
    abstract_minimum: EvidenceLevel = EvidenceLevel.E3
    strong_conclusion_minimum: EvidenceLevel = EvidenceLevel.E3
    causal_claim_minimum: EvidenceLevel = EvidenceLevel.E4

    def can_write_as_fact(self, claim: ClaimRecord) -> bool:
        return claim.level.rank >= EvidenceLevel.E1.rank and bool(
            claim.evidence_ids or claim.result_ids
        )

    def can_place_in_abstract(self, claim: ClaimRecord) -> bool:
        return claim.level.rank >= self.abstract_minimum.rank and self.can_write_as_fact(claim)

    def can_make_strong_conclusion(self, claim: ClaimRecord) -> bool:
        return claim.level.rank >= self.strong_conclusion_minimum.rank and self.can_write_as_fact(
            claim
        )

    def causal_level_is_valid(self, claim: ClaimRecord) -> bool:
        return (
            claim.claim_type != ClaimType.CAUSAL
            or claim.level.rank >= self.causal_claim_minimum.rank
        )


def derive_evidence_level(
    *,
    literature_verified: bool = False,
    internal_result: bool = False,
    statistical_support: bool = False,
    reproduced: bool = False,
    independently_corroborated: bool = False,
) -> EvidenceLevel:
    if independently_corroborated:
        return EvidenceLevel.E5
    if reproduced:
        return EvidenceLevel.E4
    if statistical_support:
        return EvidenceLevel.E3
    if internal_result:
        return EvidenceLevel.E2
    if literature_verified:
        return EvidenceLevel.E1
    return EvidenceLevel.E0
