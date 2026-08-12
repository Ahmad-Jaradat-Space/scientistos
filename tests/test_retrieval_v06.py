import pytest

from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.retrieval_v06 import (
    ReciprocalRankFusionRetriever,
    ScientificQueryExpander,
    retrieval_fingerprint,
)
from scientistos.modules.semantic_retrieval_v04 import SemanticHybridRetriever


def els():
    return [
        DocumentElement(
            "s1", "a", Modality.TEXT, "p1", "causal inference treatment effect confounding estimate"
        ),
        DocumentElement(
            "s2",
            "b",
            Modality.TEXT,
            "p2",
            "causal inference treatment effect confounding estimate almost duplicate",
        ),
        DocumentElement(
            "s3", "c", Modality.TEXT, "p3", "null result no treatment effect limitation"
        ),
        DocumentElement(
            "s4", "d", Modality.FIGURE, "fig1", "forest plot treatment effect confidence interval"
        ),
    ]


@pytest.mark.asyncio
async def test_rrf_multiview_and_modality():
    r = ReciprocalRankFusionRetriever(
        SemanticHybridRetriever(els()), expander=ScientificQueryExpander()
    )
    out = await r.retrieve(
        "causal treatment effect",
        limit=4,
        required_modalities=(Modality.FIGURE,),
        duplicate_threshold=0.75,
    )
    assert out.hits
    assert any(x.element.modality == Modality.FIGURE for x in out.hits)
    assert out.audit.query_views[0].kind == "original"
    assert len(retrieval_fingerprint(out)) == 64


@pytest.mark.asyncio
async def test_rrf_source_cap():
    x = els() + [DocumentElement("s1", "e", Modality.TEXT, "p4", "causal treatment extra")]
    r = ReciprocalRankFusionRetriever(SemanticHybridRetriever(x))
    out = await r.retrieve("causal treatment", limit=5, source_cap=1)
    src = [h.element.source_id for h in out.hits]
    assert len(src) == len(set(src))
