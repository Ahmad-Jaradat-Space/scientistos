import asyncio
import json
from pathlib import Path

from scientistos.modules.multimodal_rag import DocumentElement, Modality
from scientistos.modules.visual_rag_v04 import VisualEvidenceAnalyzer, parse_markdown_table


class V:
    async def analyze_image(self, **kw):
        return json.dumps(
            {
                "description": "line rises",
                "semantic_atoms": ["increase"],
                "numeric_values": [{"label": "x", "value": 2}],
                "axes": ["time", "value"],
                "uncertainty_encoding": "bars",
                "confidence": 0.95,
            }
        )


def test_visual_analysis(tmp_path: Path):
    (tmp_path / "x.png").write_bytes(b"abc")
    e = DocumentElement("s", "f", Modality.FIGURE, "p1", "[IMAGE]")

    async def go():
        ee, a = await VisualEvidenceAnalyzer(V()).analyze(e, image_path=tmp_path / "x.png")
        assert a.numeric_values[0][1] == 2 and ee.metadata["visual_enrichment_declared"]

    asyncio.run(go())
    t = parse_markdown_table("s", "t", "p1", "|A|B|\n|--|--|\n|1|2|")
    assert t.modality == Modality.TABLE
