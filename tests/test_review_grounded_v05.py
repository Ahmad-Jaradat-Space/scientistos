import asyncio
import json

from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.retrieval_v04 import RankedEvidence
from scientistos.modules.review_grounded_v05 import GroundedPeerReview
from scientistos.modules.review_v05 import PeerReviewOrchestrator
from scientistos.modules.semantic_retrieval_v04 import SemanticRetrievalResult


class Retriever:
    async def retrieve(self, query, *, limit=6, **kwargs):
        e = DocumentElement(
            "P1",
            "E1",
            Modality.TEXT,
            "p4",
            "A boundary-condition study reports the effect disappears under low signal.",
        )
        return SemanticRetrievalResult((RankedEvidence(e, 0.9, 0.5, 0.5, 0.9),), False, True)


class Reviewer:
    async def complete(self, *, system, user, temperature=0):
        p = json.loads(user)
        cid = next(iter(p["claims"]))
        return json.dumps(
            {
                "issues": [
                    {
                        "claim_id": cid,
                        "attack_type": "contradiction",
                        "issue": "The supplied external evidence gives a boundary condition.",
                        "severity": 4,
                        "confidence": 0.9,
                        "evidence_needed": "boundary-condition replication",
                        "falsification_test": "stratify by signal",
                    }
                ]
            }
        )


def test_grounded_review_retrieves_claim_specific_counterevidence():
    panel = PeerReviewOrchestrator([Reviewer(), Reviewer()])
    out = asyncio.run(
        GroundedPeerReview(panel, Retriever()).review(
            claims={"C1": "effect always holds"}, evidence_packet={}
        )
    )
    assert out.source_count == 1
    assert out.retrieved_by_claim["C1"]
    assert out.review.decision == "major_revision"
