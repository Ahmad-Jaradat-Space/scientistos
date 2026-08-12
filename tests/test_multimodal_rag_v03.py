from scientistos.modules.multimodal_rag import (
    DocumentElement,
    Modality,
    MultimodalFusionRetriever,
    link_caption_and_visual,
)


def test_multimodal_fusion_preserves_visual_evidence_and_source_diversity():
    els = [
        DocumentElement(
            "s1", "t1", Modality.TEXT, "p1", "ionosphere delay residual source structure"
        ),
        DocumentElement(
            "s1", "f1", Modality.FIGURE, "p2", "scatter plot residual versus structure index"
        ),
        DocumentElement(
            "s2", "t2", Modality.TEXT, "p3", "independent study of source structure residuals"
        ),
        DocumentElement(
            "s3",
            "tb1",
            Modality.TABLE,
            "p4",
            "table source structure residual mean confidence interval",
        ),
    ]
    bundle = MultimodalFusionRetriever(els).retrieve(
        "source structure residual",
        limit=3,
        require_modalities=[Modality.FIGURE, Modality.TABLE],
        max_per_source=1,
    )
    assert bundle.has_visual_evidence
    assert Modality.FIGURE in bundle.modality_coverage
    assert Modality.TABLE in bundle.modality_coverage
    assert bundle.source_coverage == 3


def test_caption_links_only_visual_parent():
    els = [
        DocumentElement("s", "f", Modality.FIGURE, "p1", "img"),
        DocumentElement("s", "c", Modality.CAPTION, "p1", "Figure 1", parent_id="f"),
    ]
    assert link_caption_and_visual(els) == (("c", "f"),)
