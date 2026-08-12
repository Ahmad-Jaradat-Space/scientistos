from __future__ import annotations

from dataclasses import dataclass

from ..providers.base import ModelProvider


@dataclass
class ScientistAgent:
    provider: ModelProvider

    async def propose(self, objective: str, evidence_digest: str) -> str:
        system = (
            "You are the Scientist authority. Generate testable scientific proposals, not conclusions. "
            "Separate observations, assumptions, hypotheses, predictions, and required tests. "
            "Do not invent evidence or citations. Return concise structured text."
        )
        user = f"OBJECTIVE:\n{objective}\n\nVERIFIED EVIDENCE:\n{evidence_digest}"
        return await self.provider.complete(system=system, user=user, temperature=0.4)

    async def synthesize(self, task: str, verified_context: str) -> str:
        system = (
            "Synthesize only from verified context. Unsupported gaps must be marked [MISSING EVIDENCE]. "
            "Preserve uncertainty and scope; do not strengthen causal language."
        )
        return await self.provider.complete(
            system=system, user=f"TASK:\n{task}\n\nCONTEXT:\n{verified_context}", temperature=0.1
        )
