import pytest

from scientistos.modules.multimodal_rag import Modality
from scientistos.modules.universal_ingest_v06 import ingest_document


def test_text(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("A paragraph.\n\nB paragraph.")
    d = ingest_document("s", p)
    assert len(d.elements) == 2


def test_html(tmp_path):
    pytest.importorskip("bs4", reason="install the 'office' extra to exercise HTML ingestion")
    h = tmp_path / "x.html"
    h.write_text("<p>Hello</p><table><tr><td>1</td></tr></table>")
    z = ingest_document("h", h)
    assert any(e.modality == Modality.TABLE for e in z.elements)


def test_docx(tmp_path):
    pytest.importorskip("docx", reason="install the 'office' extra to exercise DOCX ingestion")
    from docx import Document

    p = tmp_path / "x.docx"
    d = Document()
    d.add_paragraph("Hello")
    d.save(p)
    out = ingest_document("d", p)
    assert out.elements[0].text == "Hello"
