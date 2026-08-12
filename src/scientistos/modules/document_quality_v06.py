from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol


class PublicationStatus(str, Enum):
    ACTIVE = "active"
    CORRECTED = "corrected"
    RETRACTED = "retracted"
    EXPRESSION_OF_CONCERN = "expression_of_concern"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PublicationNotice:
    source_id: str
    status: PublicationStatus
    notice_url: str | None = None
    notice_date: str | None = None
    reason: str | None = None
    provider: str | None = None


class NoticeProvider(Protocol):
    async def lookup(
        self, *, doi: str | None, title: str | None
    ) -> Sequence[PublicationNotice]: ...


@dataclass(frozen=True)
class DocumentQualityReport:
    text_chars: int
    printable_ratio: float
    replacement_ratio: float
    page_count: int | None
    likely_scanned: bool
    likely_garbled: bool
    warnings: tuple[str, ...]


def audit_extracted_text(text: str, *, page_count: int | None = None) -> DocumentQualityReport:
    n = max(1, len(text))
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / n
    replacements = text.count("\ufffd") / n
    nonspace = len(re.sub(r"\s+", "", text))
    per_page = nonspace / max(1, page_count or 1)
    scanned = bool(page_count and per_page < 120)
    garbled = printable < 0.94 or replacements > 0.002
    warnings = []
    if scanned:
        warnings.append("very little extracted text per page; OCR/VLM fallback recommended")
    if garbled:
        warnings.append("extracted text appears garbled")
    return DocumentQualityReport(
        len(text), printable, replacements, page_count, scanned, garbled, tuple(warnings)
    )


@dataclass(frozen=True)
class RasterPage:
    page_number: int
    path: str
    sha256: str
    width: int
    height: int


def rasterize_pdf(
    pdf_path: str | Path, output_dir: str | Path, *, dpi: int = 180
) -> tuple[RasterPage, ...]:
    """Render every PDF page for OCR/VLM fallback using PyMuPDF when available."""
    import fitz

    p = Path(pdf_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(p)
    scale = dpi / 72.0
    pages = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        target = out / f"page-{i + 1:04d}.png"
        pix.save(target)
        b = target.read_bytes()
        pages.append(
            RasterPage(i + 1, str(target), hashlib.sha256(b).hexdigest(), pix.width, pix.height)
        )
    return tuple(pages)


@dataclass(frozen=True)
class StatusResolution:
    status: PublicationStatus
    notices: tuple[PublicationNotice, ...]
    conflicting: bool


async def resolve_publication_status(
    providers: Sequence[NoticeProvider], *, doi: str | None, title: str | None
) -> StatusResolution:
    notices = []
    for provider in providers:
        try:
            notices.extend(await provider.lookup(doi=doi, title=title))
        except Exception:
            continue
    priority = {
        PublicationStatus.RETRACTED: 4,
        PublicationStatus.EXPRESSION_OF_CONCERN: 3,
        PublicationStatus.CORRECTED: 2,
        PublicationStatus.ACTIVE: 1,
        PublicationStatus.UNKNOWN: 0,
    }
    statuses = {n.status for n in notices}
    status = max(statuses, key=lambda x: priority[x]) if statuses else PublicationStatus.UNKNOWN
    material = {x for x in statuses if x != PublicationStatus.UNKNOWN}
    return StatusResolution(status, tuple(notices), len(material) > 1)


def status_gate(status: PublicationStatus, *, allow_corrected: bool = True) -> tuple[bool, str]:
    if status == PublicationStatus.RETRACTED:
        return False, "retracted literature cannot be promoted as supporting evidence"
    if status == PublicationStatus.EXPRESSION_OF_CONCERN:
        return False, "expression-of-concern literature requires human adjudication"
    if status == PublicationStatus.CORRECTED and not allow_corrected:
        return False, "corrected source requires review of corrected version"
    return True, "ok"
