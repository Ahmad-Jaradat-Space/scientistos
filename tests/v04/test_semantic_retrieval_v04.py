import asyncio
import json

from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.semantic_retrieval_v04 import SemanticHybridRetriever


class E:
    async def embed(self, texts):
        return [[float("causal" in t), float("visual" in t)] for t in texts]


class R:
    async def complete(self, **kw):
        p = json.loads(kw["user"])
        return json.dumps(
            {
                "scores": [
                    {"id": x["id"], "score": 1 - i * 0.1} for i, x in enumerate(p["candidates"])
                ]
            }
        )


def test_semantic_hybrid():
    es = [
        DocumentElement("a", "1", Modality.TEXT, "p1", "causal evidence"),
        DocumentElement("b", "2", Modality.FIGURE, "p2", "visual causal chart"),
        DocumentElement("c", "3", Modality.TEXT, "p3", "unrelated"),
    ]

    async def go():
        r = await SemanticHybridRetriever(es, E(), R()).retrieve(
            "causal visual", limit=2, required_modalities=(Modality.FIGURE,)
        )
        assert (
            r.embedding_model_used
            and r.reranker_used
            and any(x.element.modality == Modality.FIGURE for x in r.hits)
        )

    asyncio.run(go())
