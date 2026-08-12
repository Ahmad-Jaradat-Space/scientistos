import tempfile
from pathlib import Path

import pytest

from scientistos.modules.document_ingest_v05 import parse_pdf_multimodal
from scientistos.modules.multimodal_rag import Modality


def test_layout_aware_pdf_ingest_extracts_blocks():
    fitz = pytest.importorskip("fitz")
    with tempfile.TemporaryDirectory() as d:
        pdf = Path(d) / "x.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Figure 1 Example result")
        page.insert_text((72, 110), "y = a*x + b")
        doc.save(pdf)
        doc.close()
        result = parse_pdf_multimodal("S", pdf, asset_dir=Path(d) / "assets")
        mods = {e.modality for e in result.parsed.elements}
        assert Modality.CAPTION in mods
        assert Modality.EQUATION in mods
        assert len(result.parsed.file_sha256) == 64
