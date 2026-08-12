import asyncio
import json

from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.rag_v05 import (
    AnswerAtom,
    DeepScientificRAG,
    ScientificAnswerAuditor,
    evidence_atom,
)
from scientistos.modules.semantic_retrieval_v04 import SemanticHybridRetriever


class Writer:
    async def complete(self, **kwargs):
        return json.dumps(
            {
                "atoms": [
                    {
                        "text": "The effect was 12%.",
                        "evidence_ids": ["e1"],
                        "confidence": 0.9,
                        "support_type": "direct",
                    }
                ],
                "abstained": False,
            }
        )


class Verifier:
    async def complete(self, **kwargs):
        return json.dumps({"verdicts": [{"index": 0, "verdict": "supported"}]})


def test_deep_rag_numeric_grounding_and_independent_verifier():
    elems = [
        DocumentElement(
            "s1", "e1", Modality.TEXT, "p1", "The reported effect was 12% in the primary analysis."
        )
    ]
    rag = DeepScientificRAG(SemanticHybridRetriever(elems), Writer(), verifier=Verifier())
    ans = asyncio.run(rag.answer("effect"))
    assert ans.audit.valid
    assert not ans.abstained


def test_numeric_mismatch_is_caught_mechanically():
    e = DocumentElement("s", "e", Modality.TEXT, "p1", "The effect was 10%.")
    audit = ScientificAnswerAuditor().audit(
        [AnswerAtom("The effect was 12%.", ("e",), 0.8, "direct")], {"e": evidence_atom(e)}
    )
    assert not audit.valid
    assert audit.numeric_mismatches == (0,)


def test_visual_claim_requires_visual_evidence():
    e = DocumentElement("s", "e", Modality.TEXT, "p1", "A decreasing trend was observed.")
    audit = ScientificAnswerAuditor().audit(
        [AnswerAtom("The figure shows a decreasing trend.", ("e",), 0.8, "direct")],
        {"e": evidence_atom(e)},
    )
    assert audit.visual_mismatches == (0,)
