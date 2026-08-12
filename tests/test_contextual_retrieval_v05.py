import asyncio

from scientistos.modules.contextual_retrieval_v05 import ContextualScientificRetriever
from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.semantic_retrieval_v04 import SemanticHybridRetriever


class FakeContext:
    async def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str:
        if "direct effect" in user:
            return '{"summary":"direct evidence","relevance":0.99,"directness":0.98,"contradiction":false,"evidence_type":"direct"}'
        return '{"summary":"background","relevance":0.2,"directness":0.1,"contradiction":false,"evidence_type":"context"}'


def test_contextual_retrieval_promotes_direct_query_specific_evidence():
    elements = [
        DocumentElement("A", "a", Modality.TEXT, "p1", "generic effect background and review"),
        DocumentElement(
            "B", "b", Modality.TEXT, "p2", "direct effect was observed in the target population"
        ),
    ]
    base = SemanticHybridRetriever(elements)
    retriever = ContextualScientificRetriever(base, FakeContext())
    out = asyncio.run(retriever.retrieve("effect in target population", limit=2))
    assert out.hits[0].element.element_id == "b"
    assert out.hits[0].element.metadata["contextual_summary"] == "direct evidence"
