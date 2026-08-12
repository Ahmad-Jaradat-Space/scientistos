import asyncio
import json

from scientistos.modules.multihop_rag_v05 import MultiHopScientificRAG
from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.retrieval_v04 import RankedEvidence
from scientistos.modules.semantic_retrieval_v04 import SemanticRetrievalResult


class R:
    async def retrieve(self, q, *, limit=10, **kwargs):
        if "contradict" in q:
            e = DocumentElement(
                "B", "E2", Modality.TEXT, "p2", "The effect was absent under low signal."
            )
        else:
            e = DocumentElement(
                "A", "E1", Modality.TEXT, "p1", "The effect was 12.5% in high signal."
            )
        return SemanticRetrievalResult((RankedEvidence(e, 0.9, 0.5, 0.5, 0.9),), False, True)


class P:
    def __init__(self):
        self.n = 0

    async def complete(self, *, system, user, temperature=0):
        if "coverage" in system:
            self.n += 1
            return json.dumps(
                {
                    "unresolved_questions": ["boundary conditions"] if self.n == 1 else [],
                    "contradictions_to_probe": ["low signal"] if self.n == 1 else [],
                    "followup_queries": ["contradict low signal"] if self.n == 1 else [],
                    "stop": self.n > 1,
                }
            )
        if "Independently verify" in system:
            p = json.loads(user)
            return json.dumps(
                {
                    "verdicts": [
                        {"index": i, "verdict": "supported"} for i, _ in enumerate(p["claims"])
                    ]
                }
            )
        return json.dumps(
            {
                "atoms": [
                    {
                        "text": "The effect was 12.5% in high signal.",
                        "evidence_ids": ["E1"],
                        "confidence": 0.9,
                        "support_type": "direct",
                    },
                    {
                        "text": "The effect can be absent under low signal.",
                        "evidence_ids": ["E2"],
                        "confidence": 0.9,
                        "support_type": "contradiction",
                    },
                ],
                "abstained": False,
            }
        )


def test_multihop_rag_expands_to_contradictory_boundary_evidence():
    p = P()
    out = asyncio.run(MultiHopScientificRAG(R(), p, p, verifier=p).answer("what is the effect?"))
    assert len(out.rounds) == 2 and out.unique_sources == 2 and not out.answer.abstained
