from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass

from ..providers.base import ModelProvider


@dataclass(frozen=True)
class ClaimAttack:
    claim_id: str
    attack_type: str
    severity: int
    issue: str
    evidence_needed: str
    falsification_test: str
    confidence: float


@dataclass(frozen=True)
class ClaimReview:
    attacks: tuple[ClaimAttack, ...]
    consequential_claims: tuple[str, ...]
    abstentions: tuple[str, ...]


ATTACK_TYPES = (
    "novelty",
    "evidence",
    "statistics",
    "causal",
    "methodology",
    "reproducibility",
    "contradiction",
    "figure_fidelity",
    "reporting",
)


class ClaimCenteredReviewer:
    """Review load-bearing claims directly rather than generating generic reviewer prose."""

    def __init__(self, providers: list[ModelProvider]):
        if len(providers) < 2:
            raise ValueError("at least two independent reviewers required")
        self.providers = providers

    async def review(
        self,
        *,
        claims: Mapping[str, str],
        evidence_packet: Mapping[str, str],
        methods_packet: str = "",
        figure_packet: Mapping[str, str] | None = None,
    ) -> ClaimReview:
        allowed = set(claims)

        async def one(provider: ModelProvider) -> dict[str, object]:
            system = (
                "Attack the load-bearing scientific claims. Return STRICT JSON {attacks:[{claim_id,attack_type,severity,issue,evidence_needed,falsification_test,confidence}],consequential_claims:[str],abstentions:[str]}. "
                f"attack_type must be one of {ATTACK_TYPES}. Do not invent external evidence. Severity 1..5. Focus on atomic weaknesses that could change conclusions."
            )
            return _json(
                await provider.complete(
                    system=system,
                    user=json.dumps(
                        {
                            "claims": claims,
                            "evidence": evidence_packet,
                            "methods": methods_packet,
                            "figures": figure_packet or {},
                        },
                        sort_keys=True,
                    ),
                    temperature=0.0,
                )
            )

        raw = await asyncio.gather(*(one(p) for p in self.providers))
        attacks = []
        conseq = set()
        abst = []
        fingerprints = set()
        for p in raw:
            conseq.update(str(x) for x in p.get("consequential_claims", []) if str(x) in allowed)
            abst.extend(str(x) for x in p.get("abstentions", []))
            for a in p.get("attacks", []):
                cid = str(a["claim_id"])
                typ = str(a["attack_type"])
                if cid not in allowed or typ not in ATTACK_TYPES:
                    raise ValueError("review attack references invalid state")
                fp = (cid, typ, str(a["issue"]).casefold().strip())
                if fp in fingerprints:
                    continue
                fingerprints.add(fp)
                attacks.append(
                    ClaimAttack(
                        cid,
                        typ,
                        int(a["severity"]),
                        str(a["issue"]),
                        str(a["evidence_needed"]),
                        str(a["falsification_test"]),
                        float(a["confidence"]),
                    )
                )
        attacks.sort(key=lambda x: (x.severity, x.confidence), reverse=True)
        return ClaimReview(tuple(attacks), tuple(sorted(conseq)), tuple(abst))


def consequential_recall(found: ClaimReview, gold_issue_claim_ids: set[str]) -> float:
    if not gold_issue_claim_ids:
        return 1.0
    hit = {a.claim_id for a in found.attacks if a.severity >= 4}
    return len(hit & gold_issue_claim_ids) / len(gold_issue_claim_ids)


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict) or set(p) != {"attacks", "consequential_claims", "abstentions"}:
        raise ValueError("review JSON contract mismatch")
    return p
