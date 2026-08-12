from __future__ import annotations

from dataclasses import dataclass

from ..models import ClaimRecord, EvidenceLevel
from ..policy import ClaimPolicy


@dataclass(frozen=True)
class RenderedClaim:
    text: str
    allowed: bool
    reason: str


def render_claim(claim: ClaimRecord, policy: ClaimPolicy | None = None) -> RenderedClaim:
    policy = policy or ClaimPolicy()
    if not policy.can_write_as_fact(claim):
        return RenderedClaim(
            text=f"[MISSING EVIDENCE: {claim.statement}]",
            allowed=False,
            reason="claim lacks minimum verifiable evidence",
        )
    qualifier = ""
    if claim.level == EvidenceLevel.E1:
        qualifier = "The literature supports the proposition that "
    elif claim.level == EvidenceLevel.E2:
        qualifier = "In the present analysis, we observed that "
    elif claim.level == EvidenceLevel.E3:
        qualifier = "The present analysis provides statistical support that "
    elif claim.level in (EvidenceLevel.E4, EvidenceLevel.E5):
        qualifier = "Reproducible evidence supports that "
    return RenderedClaim(
        text=qualifier + claim.statement.rstrip(".") + ".", allowed=True, reason="ok"
    )
