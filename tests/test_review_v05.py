import asyncio
import json

from scientistos.modules.review_v05 import PeerReviewOrchestrator


class P1:
    async def complete(self, **kwargs):
        target = json.loads(kwargs["user"])["claims"]
        cid = next(iter(target))
        return json.dumps(
            {
                "issues": [
                    {
                        "claim_id": cid,
                        "attack_type": "methodology",
                        "issue": "Missing control",
                        "severity": 4,
                        "confidence": 0.8,
                        "evidence_needed": "control",
                        "falsification_test": "add control",
                    }
                ]
            }
        )


class P2:
    async def complete(self, **kwargs):
        target = json.loads(kwargs["user"])["claims"]
        cid = next(iter(target))
        return json.dumps(
            {
                "issues": [
                    {
                        "claim_id": cid,
                        "attack_type": "evidence",
                        "issue": "Evidence is indirect",
                        "severity": 3,
                        "confidence": 0.7,
                        "evidence_needed": "direct evidence",
                        "falsification_test": "retrieve source",
                    }
                ]
            }
        )


def test_claim_prioritized_review_and_calibration():
    r = asyncio.run(
        PeerReviewOrchestrator([P1(), P2()]).review(
            claims={"C1": "Main", "C2": "Minor"},
            evidence_packet={"E1": "x"},
            claim_importance={"C1": 2, "C2": 0.2},
        )
    )
    assert r.reviewer_count == 2
    assert r.issues
    assert r.decision in {
        "major_revision",
        "minor_revision",
        "reject_or_fundamental_redesign",
        "provisionally_acceptable",
    }
    cal = PeerReviewOrchestrator.calibrate(
        r,
        gold_positive_keys={(r.issues[0].claim_id, r.issues[0].attack_type)},
        all_candidate_keys={(r.issues[0].claim_id, r.issues[0].attack_type), ("C2", "novelty")},
    )
    assert cal.estimated_recall is not None
    assert 0 <= cal.estimated_false_positive_rate <= 1


def test_assignments_prioritize_load_bearing_claim():
    o = PeerReviewOrchestrator([P1(), P2()])
    a = o.assignments({"C1": "main", "C2": "small", "C3": "other"}, {"C1": 10, "C2": 1, "C3": 0.5})
    assert all("C1" in x.target_claim_ids for x in a)
