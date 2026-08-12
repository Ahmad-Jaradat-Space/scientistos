from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .document_ingest import ParsedDocument
from .multimodal_rag import DocumentElement, Modality


@dataclass(frozen=True)
class ExtractedAsset:
    element_id: str
    path: Path
    sha256: str
    page: int
    bbox: tuple[float, float, float, float] | None
    kind: str


@dataclass(frozen=True)
class MultimodalParsedDocument:
    parsed: ParsedDocument
    assets: tuple[ExtractedAsset, ...]


def parse_pdf_multimodal(
    source_id: str,
    path: str | Path,
    *,
    asset_dir: str | Path,
    render_sparse_pages: bool = True,
    sparse_text_threshold: int = 80,
) -> MultimodalParsedDocument:
    """Layout-aware scientific PDF ingestion using PyMuPDF when available.

    Extracts text blocks, captions, equation-like blocks, raster images and structured tables while
    preserving page/bounding-box provenance. VLM interpretation remains a separate explicit step.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Install ScientistOS with the 'multimodal' extra for layout-aware PDF ingestion"
        ) from exc
    p = Path(path)
    out = Path(asset_dir)
    out.mkdir(parents=True, exist_ok=True)
    file_digest = hashlib.sha256(p.read_bytes()).hexdigest()
    doc = fitz.open(p)
    elements: list[DocumentElement] = []
    assets: list[ExtractedAsset] = []
    warnings = []
    for page_index, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks")
        caption_blocks = []
        for bi, block in enumerate(blocks):
            x0, y0, x1, y1, text, *_ = block
            text = " ".join(str(text).split())
            if not text:
                continue
            bbox = (float(x0), float(y0), float(x1), float(y1))
            eid = f"p{page_index}:block:{bi}"
            modality = (
                Modality.CAPTION
                if re.match(r"^(figure|fig\.|table)\s*\d+", text, re.I)
                else Modality.TEXT
            )
            if modality == Modality.CAPTION:
                caption_blocks.append((bbox, eid, text))
            elements.append(
                DocumentElement(
                    source_id,
                    eid,
                    modality,
                    f"page {page_index}; bbox {bbox}",
                    text,
                    page=page_index,
                    metadata={"bbox": bbox, "layout_block": True},
                )
            )
            if "=" in text and sum(ch in "+-*/^∑∫√()[]" for ch in text) >= 2:
                elements.append(
                    DocumentElement(
                        source_id,
                        f"p{page_index}:eq:{bi}",
                        Modality.EQUATION,
                        f"page {page_index}; bbox {bbox}",
                        text,
                        page=page_index,
                        parent_id=eid,
                        metadata={"bbox": bbox},
                    )
                )

        # Extract embedded raster images and preserve files for actual VLM analysis.
        for ii, img in enumerate(page.get_images(full=True)):
            xref = int(img[0])
            try:
                info = doc.extract_image(xref)
                raw = info["image"]
                ext = str(info.get("ext") or "bin")
                digest = hashlib.sha256(raw).hexdigest()
                asset_path = out / f"{source_id}_p{page_index}_img{ii}_{digest[:12]}.{ext}"
                asset_path.write_bytes(raw)
                rects = page.get_image_rects(xref)
                rect = rects[0] if rects else None
                bbox = (
                    tuple(float(x) for x in (rect.x0, rect.y0, rect.x1, rect.y1)) if rect else None
                )
                eid = f"p{page_index}:figure:{ii}"
                nearest = _nearest_caption(bbox, caption_blocks)
                elements.append(
                    DocumentElement(
                        source_id,
                        eid,
                        Modality.FIGURE,
                        f"page {page_index}; image {ii + 1}",
                        f"[VISUAL ASSET {asset_path.name}]",
                        page=page_index,
                        parent_id=nearest[1] if nearest else None,
                        metadata={
                            "sha256": digest,
                            "asset_path": str(asset_path),
                            "bbox": bbox,
                            "caption_text": nearest[2] if nearest else None,
                        },
                    )
                )
                assets.append(ExtractedAsset(eid, asset_path, digest, page_index, bbox, "figure"))
            except Exception as exc:
                warnings.append(
                    f"page {page_index}: image {ii + 1} extraction failed: {type(exc).__name__}"
                )

        # Scanned/image-dominant pages may expose almost no extractable text. Render the full page
        # so a VLM can recover visible text/layout instead of silently dropping the page.
        page_text = " ".join(str(b[4]) for b in blocks if len(b) > 4).strip()
        if render_sparse_pages and len(page_text) < sparse_text_threshold:
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                raw = pix.tobytes("png")
                digest = hashlib.sha256(raw).hexdigest()
                asset_path = out / f"{source_id}_p{page_index}_page_{digest[:12]}.png"
                asset_path.write_bytes(raw)
                eid = f"p{page_index}:page_image"
                elements.append(
                    DocumentElement(
                        source_id,
                        eid,
                        Modality.FIGURE,
                        f"page {page_index}; full-page raster",
                        f"[PAGE VISUAL ASSET {asset_path.name}]",
                        page=page_index,
                        metadata={
                            "sha256": digest,
                            "asset_path": str(asset_path),
                            "page_raster": True,
                            "needs_visual_ocr": True,
                        },
                    )
                )
                assets.append(
                    ExtractedAsset(
                        eid,
                        asset_path,
                        digest,
                        page_index,
                        (0.0, 0.0, float(page.rect.width), float(page.rect.height)),
                        "page",
                    )
                )
            except Exception as exc:
                warnings.append(
                    f"page {page_index}: sparse-page rendering failed: {type(exc).__name__}"
                )

        # Newer PyMuPDF exposes table finding. Keep this optional and fail-soft for older builds.
        finder = getattr(page, "find_tables", None)
        if callable(finder):
            try:
                found = finder()
                for ti, table in enumerate(getattr(found, "tables", []) or []):
                    data = table.extract()
                    if not data:
                        continue
                    bbox = tuple(float(x) for x in table.bbox)
                    text = "; ".join(
                        " | ".join("" if c is None else str(c) for c in row) for row in data
                    )
                    eid = f"p{page_index}:table:{ti}"
                    elements.append(
                        DocumentElement(
                            source_id,
                            eid,
                            Modality.TABLE,
                            f"page {page_index}; bbox {bbox}",
                            text,
                            page=page_index,
                            metadata={"bbox": bbox, "rows": data, "structured_table": True},
                        )
                    )
                    # Render the table region for visual verification as well as structured retrieval.
                    pix = page.get_pixmap(
                        clip=fitz.Rect(*bbox), matrix=fitz.Matrix(2, 2), alpha=False
                    )
                    raw = pix.tobytes("png")
                    digest = hashlib.sha256(raw).hexdigest()
                    asset_path = out / f"{source_id}_p{page_index}_table{ti}_{digest[:12]}.png"
                    asset_path.write_bytes(raw)
                    assets.append(
                        ExtractedAsset(eid, asset_path, digest, page_index, bbox, "table")
                    )
            except Exception as exc:
                warnings.append(f"page {page_index}: table extraction failed: {type(exc).__name__}")
    doc.close()
    parsed = ParsedDocument(source_id, tuple(elements), file_digest, tuple(warnings))
    return MultimodalParsedDocument(parsed, tuple(assets))


def _nearest_caption(
    bbox: tuple[float, float, float, float] | None,
    captions: list[tuple[tuple[float, float, float, float], str, str]],
):
    if bbox is None or not captions:
        return None
    x0, y0, x1, y1 = bbox

    def dist(c):
        cb, _, _ = c
        cx = (cb[0] + cb[2]) / 2
        cy = (cb[1] + cb[3]) / 2
        ix = (x0 + x1) / 2
        iy = (y0 + y1) / 2
        # vertical distance dominates because scientific captions are usually above/below figures.
        return abs(cy - iy) + 0.25 * abs(cx - ix)

    return min(captions, key=dist)


async def enrich_multimodal_assets(
    document: MultimodalParsedDocument,
    *,
    vision_provider: Any,
    min_confidence: float = 0.60,
    fail_closed: bool = False,
) -> MultimodalParsedDocument:
    """Run actual visual/table assets through a VLM while preserving source provenance.

    The VLM may describe only what is visibly supported. Low-confidence analyses remain marked as
    unverified and are not silently promoted into evidence. Structured table text extracted by the
    PDF backend is retained alongside the visual interpretation so downstream RAG can cross-check
    the two representations.
    """
    from .visual_rag_v04 import VisualEvidenceAnalyzer

    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0,1]")
    analyzer = VisualEvidenceAnalyzer(vision_provider)
    by_asset = {asset.element_id: asset for asset in document.assets}
    enriched: list[DocumentElement] = []
    warnings = list(document.parsed.warnings)
    for element in document.parsed.elements:
        asset = by_asset.get(element.element_id)
        if asset is None or element.modality not in {Modality.FIGURE, Modality.TABLE}:
            enriched.append(element)
            continue
        instruction = (
            "Analyze this scientific figure/table for evidence retrieval. Transcribe readable labels, "
            "axes, legend semantics, uncertainty encodings, and numeric values only when they are "
            "actually legible. Do not infer hidden values. For tables, cross-check row/column structure."
        )
        try:
            visual, analysis = await analyzer.analyze(
                element, image_path=asset.path, instruction=instruction
            )
            metadata = dict(visual.metadata)
            metadata["visual_verified"] = analysis.confidence >= min_confidence
            metadata["visual_confidence_threshold"] = min_confidence
            metadata["original_structured_text"] = (
                element.text if element.modality == Modality.TABLE else None
            )
            text_parts = [analysis.description]
            if analysis.semantic_atoms:
                text_parts.append("Evidence atoms: " + "; ".join(analysis.semantic_atoms))
            if analysis.numeric_values:
                text_parts.append(
                    "Visible values: "
                    + "; ".join(f"{label}={value:g}" for label, value in analysis.numeric_values)
                )
            enriched.append(
                DocumentElement(
                    source_id=visual.source_id,
                    element_id=visual.element_id,
                    modality=visual.modality,
                    locator=visual.locator,
                    text="\n".join(x for x in text_parts if x),
                    page=visual.page,
                    parent_id=visual.parent_id,
                    metadata=metadata,
                )
            )
            if analysis.confidence < min_confidence:
                warnings.append(
                    f"{element.element_id}: visual analysis confidence {analysis.confidence:.2f} below {min_confidence:.2f}"
                )
        except Exception as exc:
            if fail_closed:
                raise
            metadata = dict(element.metadata)
            metadata["visual_verified"] = False
            metadata["visual_error"] = type(exc).__name__
            enriched.append(
                DocumentElement(
                    source_id=element.source_id,
                    element_id=element.element_id,
                    modality=element.modality,
                    locator=element.locator,
                    text=element.text,
                    page=element.page,
                    parent_id=element.parent_id,
                    metadata=metadata,
                )
            )
            warnings.append(f"{element.element_id}: VLM enrichment failed: {type(exc).__name__}")
    return MultimodalParsedDocument(
        ParsedDocument(
            document.parsed.source_id, tuple(enriched), document.parsed.file_sha256, tuple(warnings)
        ),
        document.assets,
    )
