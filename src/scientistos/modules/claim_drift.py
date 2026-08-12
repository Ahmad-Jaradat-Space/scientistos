from __future__ import annotations

import re
from dataclasses import dataclass

from .evidence import numeric_tokens

_CAUSAL = re.compile(r"\b(cause|causes|caused|causal|leads? to|drives?|results? in)\b", re.I)
_ASSOC = re.compile(
    r"\b(associated|association|correlated|correlation|linked|relationship)\b", re.I
)
_HEDGE = re.compile(r"\b(may|might|could|suggests?|possibly|approximately|consistent with)\b", re.I)


@dataclass(frozen=True)
class DriftFinding:
    category: str
    blocking: bool
    message: str


@dataclass(frozen=True)
class ClaimDriftAudit:
    original: str
    revised: str
    findings: tuple[DriftFinding, ...]

    @property
    def passed(self) -> bool:
        return not any(f.blocking for f in self.findings)


def audit_claim_drift(original: str, revised: str) -> ClaimDriftAudit:
    findings: list[DriftFinding] = []
    old_nums, new_nums = set(numeric_tokens(original)), set(numeric_tokens(revised))
    if old_nums != new_nums:
        findings.append(
            DriftFinding(
                "numeric", True, f"numeric tokens changed: {sorted(old_nums)} -> {sorted(new_nums)}"
            )
        )
    old_causal, new_causal = bool(_CAUSAL.search(original)), bool(_CAUSAL.search(revised))
    old_assoc = bool(_ASSOC.search(original))
    if new_causal and not old_causal and old_assoc:
        findings.append(
            DriftFinding(
                "causal_strengthening",
                True,
                "association language was strengthened to causal language",
            )
        )
    if _HEDGE.search(original) and not _HEDGE.search(revised):
        findings.append(
            DriftFinding("uncertainty", True, "an uncertainty/hedging qualifier was removed")
        )
    return ClaimDriftAudit(original, revised, tuple(findings))
