from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..providers.base import ModelProvider
from .review_v04 import ATTACK_TYPES, ClaimAttack


@dataclass(frozen=True)
class ReviewerAssignment:
    name: str
    dimensions: tuple[str, ...]
    target_claim_ids: tuple[str, ...]


@dataclass(frozen=True)
class AggregatedIssue:
    claim_id: str
    attack_type: str
    issue: str
    severity: int
    confidence: float
    reviewer_support: int
    evidence_needed: tuple[str, ...]
    falsification_tests: tuple[str, ...]
    consequentiality: float


@dataclass(frozen=True)
class CalibratedPeerReview:
    issues: tuple[AggregatedIssue, ...]
    decision: str
    unresolved_claim_ids: tuple[str, ...]
    reviewer_count: int
    estimated_false_positive_rate: float | None = None
    estimated_recall: float | None = None


class PeerReviewOrchestrator:
    """Claim-prioritized, cross-reviewer peer review with atomic issue aggregation.

    Reviewers are assigned dimensions and high-centrality claims, not asked for generic prose. The
    aggregator preserves disagreement and never averages a fatal issue into harmlessness.
    """

    def __init__(self, providers: Sequence[ModelProvider]):
        if len(providers) < 2:
            raise ValueError("at least two independent reviewer providers required")
        self.providers = tuple(providers)

    def assignments(
        self, claims: Mapping[str, str], claim_importance: Mapping[str, float] | None = None
    ) -> tuple[ReviewerAssignment, ...]:
        importance = claim_importance or {k: 1.0 for k in claims}
        ordered = sorted(claims, key=lambda k: (float(importance.get(k, 0.0)), k), reverse=True)
        bundles = (
            ("validity", ("methodology", "statistics", "causal", "measurement")),
            ("evidence", ("evidence", "contradiction", "novelty")),
            ("reproduction", ("reproducibility", "figure_fidelity", "reporting")),
        )
        assignments = []
        for i in range(len(self.providers)):
            name, dims = bundles[i % len(bundles)]
            # All reviewers see the most important half, with rotating tail coverage.
            head_n = max(1, (len(ordered) + 1) // 2)
            targets = list(ordered[:head_n])
            tail = ordered[head_n:]
            targets.extend(tail[i :: len(self.providers)])
            assignments.append(
                ReviewerAssignment(f"{name}-{i + 1}", dims, tuple(dict.fromkeys(targets)))
            )
        return tuple(assignments)

    async def review(
        self,
        *,
        claims: Mapping[str, str],
        evidence_packet: Mapping[str, str],
        methods_packet: str = "",
        figures_packet: Mapping[str, str] | None = None,
        claim_importance: Mapping[str, float] | None = None,
    ) -> CalibratedPeerReview:
        assignments = self.assignments(claims, claim_importance)
        importance = claim_importance or {k: 1.0 for k in claims}

        async def one(provider: ModelProvider, assignment: ReviewerAssignment):
            target = {k: claims[k] for k in assignment.target_claim_ids}
            raw = await provider.complete(
                system=(
                    "Perform claim-centered scientific peer review. Return STRICT JSON "
                    '{"issues":[{"claim_id":str,"attack_type":str,"issue":str,"severity":1..5,"confidence":0..1,'
                    '"evidence_needed":str,"falsification_test":str}]}. '
                    f"Review only these dimensions: {assignment.dimensions}. attack_type must be one of {ATTACK_TYPES}. "
                    "Prioritize defects capable of changing a load-bearing conclusion. Do not rewrite prose and do not invent external evidence."
                ),
                user=json.dumps(
                    {
                        "claims": target,
                        "evidence": evidence_packet,
                        "methods": methods_packet,
                        "figures": figures_packet or {},
                    },
                    sort_keys=True,
                ),
                temperature=0.0,
            )
            return _json(raw)

        payloads = await asyncio.gather(
            *(one(p, a) for p, a in zip(self.providers, assignments, strict=True))
        )
        raw_issues: list[ClaimAttack] = []
        allowed = set(claims)
        for payload in payloads:
            rows = payload.get("issues", [])
            if not isinstance(rows, list):
                raise ValueError("review issues must be a list")
            for r in rows:
                if not isinstance(r, dict):
                    continue
                cid, typ = str(r.get("claim_id", "")), str(r.get("attack_type", ""))
                if cid not in allowed or typ not in ATTACK_TYPES:
                    raise ValueError("review references invalid scientific state")
                raw_issues.append(
                    ClaimAttack(
                        cid,
                        typ,
                        int(r["severity"]),
                        str(r["issue"]),
                        str(r["evidence_needed"]),
                        str(r["falsification_test"]),
                        float(r["confidence"]),
                    )
                )

        grouped: dict[tuple[str, str, str], list[ClaimAttack]] = {}
        for a in raw_issues:
            key = (a.claim_id, a.attack_type, _normalize_issue(a.issue))
            grouped.setdefault(key, []).append(a)
        aggregated = []
        for (cid, typ, _), rows in grouped.items():
            # Fatal/high-severity findings are preserved using max severity; confidence aggregates conservatively.
            severity = max(r.severity for r in rows)
            confidence = 1.0
            for r in rows:
                confidence *= 1 - max(0, min(1, r.confidence))
            confidence = 1 - confidence
            support = len(rows)
            consequentiality = float(importance.get(cid, 1.0)) * severity * confidence
            aggregated.append(
                AggregatedIssue(
                    cid,
                    typ,
                    rows[0].issue,
                    severity,
                    confidence,
                    support,
                    tuple(dict.fromkeys(r.evidence_needed for r in rows)),
                    tuple(dict.fromkeys(r.falsification_test for r in rows)),
                    consequentiality,
                )
            )
        aggregated.sort(key=lambda x: (x.consequentiality, x.severity, x.confidence), reverse=True)
        blocking = [x for x in aggregated if x.severity >= 4 and x.confidence >= 0.55]
        if any(x.severity == 5 for x in blocking):
            decision = "reject_or_fundamental_redesign"
        elif blocking:
            decision = "major_revision"
        elif any(x.severity >= 3 for x in aggregated):
            decision = "minor_revision"
        else:
            decision = "provisionally_acceptable"
        unresolved = tuple(dict.fromkeys(x.claim_id for x in blocking))
        return CalibratedPeerReview(tuple(aggregated), decision, unresolved, len(self.providers))

    @staticmethod
    def calibrate(
        review: CalibratedPeerReview,
        *,
        gold_positive_keys: set[tuple[str, str]],
        all_candidate_keys: set[tuple[str, str]],
    ) -> CalibratedPeerReview:
        predicted = {
            (x.claim_id, x.attack_type)
            for x in review.issues
            if x.severity >= 3 and x.confidence >= 0.5
        }
        tp = len(predicted & gold_positive_keys)
        fp = len(predicted - gold_positive_keys)
        fn = len(gold_positive_keys - predicted)
        recall = tp / max(1, tp + fn)
        fpr = fp / max(1, len(all_candidate_keys - gold_positive_keys))
        return CalibratedPeerReview(
            review.issues,
            review.decision,
            review.unresolved_claim_ids,
            review.reviewer_count,
            fpr,
            recall,
        )


@dataclass(frozen=True)
class RebuttalAssessment:
    resolved: tuple[int, ...]
    unresolved: tuple[int, ...]
    regressions: tuple[str, ...]
    recommendation: str


class RebuttalEvaluator:
    def __init__(self, provider: ModelProvider):
        self.provider = provider

    async def assess(
        self, review: CalibratedPeerReview, rebuttal: str, revised_claims: Mapping[str, str]
    ) -> RebuttalAssessment:
        packet = [
            {
                "index": i,
                "claim_id": x.claim_id,
                "type": x.attack_type,
                "issue": x.issue,
                "severity": x.severity,
            }
            for i, x in enumerate(review.issues)
        ]
        raw = await self.provider.complete(
            system=(
                "Assess whether each review issue is actually resolved by the rebuttal/revision. Return STRICT JSON "
                '{"resolved":[int],"unresolved":[int],"regressions":[str],"recommendation":str}. '
                "Do not accept promises as resolution; require a concrete manuscript/analysis change or evidence."
            ),
            user=json.dumps(
                {"issues": packet, "rebuttal": rebuttal, "revised_claims": revised_claims},
                sort_keys=True,
            ),
            temperature=0.0,
        )
        p = _json(raw)
        n = len(review.issues)
        resolved = tuple(sorted({int(x) for x in p.get("resolved", []) if 0 <= int(x) < n}))
        unresolved = tuple(sorted({int(x) for x in p.get("unresolved", []) if 0 <= int(x) < n}))
        if set(resolved) & set(unresolved):
            raise ValueError("issue cannot be both resolved and unresolved")
        return RebuttalAssessment(
            resolved,
            unresolved,
            tuple(str(x) for x in p.get("regressions", [])),
            str(p.get("recommendation", "")),
        )


def _normalize_issue(text: str) -> str:
    return " ".join(text.casefold().split())


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
