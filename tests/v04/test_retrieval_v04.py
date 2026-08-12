from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.retrieval_v04 import (
    HybridScientificRetriever,
    estimate_search_completeness,
    pseudo_relevance_expansion,
)


def _e(i, text, src="s", mod=Modality.TEXT):
    return DocumentElement(src, str(i), mod, "p1", text)


def test_hybrid_and_diversity():
    r = HybridScientificRetriever(
        [
            _e(1, "causal hidden confounding experiment", "a"),
            _e(2, "causal experiment results", "a"),
            _e(3, "hidden confounding sensitivity", "b"),
            _e(4, "figure causal diagram", "c", Modality.FIGURE),
        ]
    )
    h = r.retrieve(
        "causal confounding", limit=3, required_modalities=[Modality.FIGURE], source_cap=1
    )
    assert (
        len(h) == 3
        and h[0].element.modality == Modality.FIGURE
        and len({x.element.source_id for x in h}) == 3
    )


def test_completeness_and_prf():
    c = estimate_search_completeness(
        [{"a", "b"}, {"b", "c"}, {"a", "b", "c"}], facet_coverage={"method": True, "theory": True}
    )
    assert c.saturation == 1.0 and not c.should_continue
    assert "confounder" in pseudo_relevance_expansion(
        "causal", ["hidden confounder confounder treatment"]
    )
