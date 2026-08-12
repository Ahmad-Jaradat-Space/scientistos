import asyncio
from pathlib import Path

from scientistos.modules.document_ingest import ParsedDocument
from scientistos.modules.document_ingest_v05 import (
    ExtractedAsset,
    MultimodalParsedDocument,
    enrich_multimodal_assets,
)
from scientistos.modules.multimodal_rag import DocumentElement, Modality


class FakeVision:
    async def analyze_image(self, *, image_bytes: bytes, instruction: str) -> str:
        assert image_bytes == b"png"
        return '{"description":"Accuracy increases with sample size.","semantic_atoms":["accuracy rises"],"numeric_values":[{"label":"n=100","value":0.91}],"axes":["sample size","accuracy"],"uncertainty_encoding":"error bars","confidence":0.94}'


def test_layout_assets_are_visually_enriched_and_marked_verified(tmp_path: Path):
    asset = tmp_path / "fig.png"
    asset.write_bytes(b"png")
    element = DocumentElement(
        "S1",
        "p1:figure:0",
        Modality.FIGURE,
        "page 1",
        "[VISUAL ASSET]",
        page=1,
        metadata={"sha256": "x"},
    )
    parsed = MultimodalParsedDocument(
        ParsedDocument("S1", (element,), "digest"),
        (ExtractedAsset(element.element_id, asset, "x", 1, None, "figure"),),
    )
    out = asyncio.run(enrich_multimodal_assets(parsed, vision_provider=FakeVision()))
    e = out.parsed.elements[0]
    assert e.metadata["visual_verified"] is True
    assert "0.91" in e.text and "accuracy rises" in e.text
