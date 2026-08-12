import asyncio
import json

from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.rag_v04 import FullScientificRAG
from scientistos.modules.semantic_retrieval_v04 import SemanticHybridRetriever


class E:
    async def embed(self, texts):
        return [[1.0, 0.0] if "effect" in t else [0.0, 1.0] for t in texts]


class P:
    async def complete(self, **kw):
        p = json.loads(kw["user"])
        e = p["evidence"][0]
        return json.dumps(
            {
                "atoms": [
                    {
                        "text": "effect exists",
                        "evidence_ids": [e["element_id"]],
                        "confidence": 0.9,
                        "requires_visual": e["modality"] in ["figure", "table"],
                    }
                ],
                "abstained": False,
                "unsupported_claims": [],
            }
        )


def test_full_rag():
    es = [DocumentElement("s", "e", Modality.TEXT, "p1", "effect evidence")]

    async def go():
        a = await FullScientificRAG(SemanticHybridRetriever(es, E()), P()).answer("effect")
        assert a.atoms[0].source_ids == ("s",)

    asyncio.run(go())
