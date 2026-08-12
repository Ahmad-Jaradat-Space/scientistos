from __future__ import annotations

from dataclasses import dataclass

from ..providers.base import ModelProvider


@dataclass
class AuditorAgent:
    provider: ModelProvider

    async def attack_hypothesis(self, hypothesis: str, context: str) -> str:
        system = (
            "You are the independent Auditor. Your job is falsification, not improvement. "
            "Look for confounding, leakage, selection effects, measurement error, model misspecification, "
            "multiple testing, circularity, coding artifacts, non-identifiability, and contradictory evidence. "
            "For each concern propose a discriminating test. Never silently repair the hypothesis."
        )
        return await self.provider.complete(
            system=system,
            user=f"HYPOTHESIS:\n{hypothesis}\n\nAVAILABLE CONTEXT:\n{context}",
            temperature=0.2,
        )

    async def audit_claim(self, claim: str, evidence_digest: str) -> str:
        system = (
            "Audit whether the supplied evidence entails the claim at the stated scope. "
            "Distinguish existence, relevance, entailment, numerical agreement, and causal sufficiency. "
            "If evidence is insufficient, say so explicitly."
        )
        return await self.provider.complete(
            system=system,
            user=f"CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence_digest}",
            temperature=0.0,
        )
