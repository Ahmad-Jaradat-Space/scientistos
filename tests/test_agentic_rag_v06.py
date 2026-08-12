import json

import pytest

from scientistos.modules.agentic_rag_v06 import BudgetedAgenticRAG, RetrievalBudget
from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.retrieval_v04 import RankedEvidence
from scientistos.modules.semantic_retrieval_v04 import SemanticRetrievalResult


class M:
    def __init__(self, mode):
        self.mode = mode

    async def complete(self, system, user, temperature=0):
        if "Control an iterative" in system:
            return json.dumps({"action": "stop", "queries": [], "reason": "ok"})
        if "Independently verify" in system:
            return json.dumps({"verdicts": [{"index": 0, "verdict": "supported"}]})
        return json.dumps(
            {
                "atoms": [
                    {
                        "text": "Supported fact.",
                        "evidence_ids": ["e1"],
                        "confidence": 1,
                        "support_type": "direct",
                    }
                ],
                "abstained": False,
            }
        )


class R:
    async def retrieve(self, q, limit=12, **kwargs):
        e = DocumentElement(
            "s" + str(abs(hash(q)) % 10), "e1", Modality.TEXT, "p1", "Supported fact."
        )
        return SemanticRetrievalResult((RankedEvidence(e, 1, 1, 1, 1),), False, False)


@pytest.mark.asyncio
async def test_budgeted_agentic_rag_runs():
    out = await BudgetedAgenticRAG(R(), M("p"), M("w")).answer(
        "q", budget=RetrievalBudget(max_rounds=1, min_sources=1)
    )
    assert out.trace.rounds == 1 and out.answer.audit.valid
