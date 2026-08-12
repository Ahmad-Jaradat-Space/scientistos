import pytest

from scientistos.modules.multimodal_rag import DocumentElement, Modality, MultimodalFusionRetriever
from scientistos.modules.scientific_rag import ScientificRAG


class P:
    async def complete(self, **kwargs):
        return '{"statements":[{"text":"Supported result","element_ids":["t1"],"confidence":0.9}],"abstained":false}'


@pytest.mark.asyncio
async def test_rag_enforces_element_citations():
    r = ScientificRAG(
        MultimodalFusionRetriever(
            [DocumentElement("s", "t1", Modality.TEXT, "p1", "supported result")]
        ),
        P(),
    )
    ans = await r.answer("result")
    assert ans.statements[0].element_ids == ("t1",)
