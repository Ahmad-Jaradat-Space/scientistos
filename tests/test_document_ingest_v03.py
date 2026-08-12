from scientistos.modules.document_ingest import enrich_visual_element
from scientistos.modules.multimodal_rag import DocumentElement, Modality


def test_visual_enrichment_preserves_locator_and_provenance():
    e = DocumentElement(
        "s", "f", Modality.FIGURE, "page 2", "[IMAGE sha256=x]", page=2, metadata={"sha256": "x"}
    )
    x = enrich_visual_element(e, description="scatter plot", structured_data={"x": "time"})
    assert (
        x.locator == "page 2"
        and x.metadata["sha256"] == "x"
        and x.metadata["visual_enrichment_declared"]
    )
