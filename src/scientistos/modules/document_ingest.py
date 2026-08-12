from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .multimodal_rag import DocumentElement, Modality


@dataclass(frozen=True)
class ParsedDocument:
    source_id: str
    elements: tuple[DocumentElement, ...]
    file_sha256: str
    warnings: tuple[str, ...] = ()


def parse_pdf(source_id: str, path: str | Path) -> ParsedDocument:
    """Extract page text, captions, equations, and image placeholders from a scientific PDF.

    This parser intentionally preserves provenance and modality boundaries. It does not claim OCR or
    chart understanding. Image bytes are represented by content hashes so an external VLM can enrich
    them without losing linkage to the source page.
    """
    from pypdf import PdfReader

    p = Path(path)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    reader = PdfReader(str(p))
    elements: list[DocumentElement] = []
    warnings: list[str] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            elements.append(
                DocumentElement(
                    source_id,
                    f"p{page_no}:text",
                    Modality.TEXT,
                    f"page {page_no}",
                    text,
                    page=page_no,
                )
            )
            # Caption extraction is conservative and line-based.
            for i, line in enumerate(text.splitlines()):
                stripped = line.strip()
                if re.match(r"^(figure|fig\.|table)\s*\d+", stripped, re.I):
                    modality = Modality.CAPTION
                    elements.append(
                        DocumentElement(
                            source_id,
                            f"p{page_no}:caption:{i}",
                            modality,
                            f"page {page_no}; line {i + 1}",
                            stripped,
                            page=page_no,
                        )
                    )
            # Equation-like blocks: require an equals sign plus mathematical operator/symbol density.
            for i, line in enumerate(text.splitlines()):
                stripped = line.strip()
                if "=" in stripped and sum(ch in "+-*/^∑∫√()[]" for ch in stripped) >= 2:
                    elements.append(
                        DocumentElement(
                            source_id,
                            f"p{page_no}:eq:{i}",
                            Modality.EQUATION,
                            f"page {page_no}; line {i + 1}",
                            stripped,
                            page=page_no,
                        )
                    )
        try:
            for i, image in enumerate(page.images):
                raw = image.data
                image_hash = hashlib.sha256(raw).hexdigest()
                elements.append(
                    DocumentElement(
                        source_id,
                        f"p{page_no}:figure:{i}",
                        Modality.FIGURE,
                        f"page {page_no}; image {i + 1}",
                        f"[IMAGE sha256={image_hash} name={image.name}]",
                        page=page_no,
                        metadata={"sha256": image_hash, "name": image.name},
                    )
                )
        except Exception as exc:  # malformed images should not drop textual evidence
            warnings.append(f"page {page_no}: image extraction failed: {type(exc).__name__}")
    return ParsedDocument(source_id, tuple(elements), digest, tuple(warnings))


def enrich_visual_element(
    element: DocumentElement, *, description: str, structured_data: dict[str, object] | None = None
) -> DocumentElement:
    if element.modality not in {Modality.FIGURE, Modality.TABLE}:
        raise ValueError("only visual/table elements may be visually enriched")
    metadata = dict(element.metadata)
    metadata["visual_enrichment"] = structured_data or {}
    metadata["visual_enrichment_declared"] = True
    return DocumentElement(
        source_id=element.source_id,
        element_id=element.element_id,
        modality=element.modality,
        locator=element.locator,
        text=description,
        page=element.page,
        parent_id=element.parent_id,
        metadata=metadata,
    )
