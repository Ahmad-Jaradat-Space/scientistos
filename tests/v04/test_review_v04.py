import asyncio
import json

from scientistos.modules.review_v04 import ClaimCenteredReviewer, consequential_recall


class P:
    async def complete(self, **kw):
        return json.dumps(
            {
                "attacks": [
                    {
                        "claim_id": "C1",
                        "attack_type": "statistics",
                        "severity": 5,
                        "issue": "no uncertainty",
                        "evidence_needed": "CI",
                        "falsification_test": "bootstrap",
                        "confidence": 0.9,
                    }
                ],
                "consequential_claims": ["C1"],
                "abstentions": [],
            }
        )


def test_claim_review():
    async def go():
        r = await ClaimCenteredReviewer([P(), P()]).review(claims={"C1": "x"}, evidence_packet={})
        assert consequential_recall(r, {"C1"}) == 1 and len(r.attacks) == 1

    asyncio.run(go())
