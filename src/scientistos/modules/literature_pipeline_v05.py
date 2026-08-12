from __future__ import annotations

import asyncio
import hashlib
import html
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..providers.base import EmbeddingProvider, VisionProvider
from .document_ingest_v05 import enrich_multimodal_assets, parse_pdf_multimodal
from .evidence_index_v05 import PersistentEvidenceIndex
from .fulltext_acquire_v05 import AcquiredFullText, SafeFullTextAcquirer
from .literature import Work, canonical_work_key
from .literature_v04 import FullTextResolver
from .multimodal_rag import DocumentElement, Modality


@dataclass(frozen=True)
class WorkIngestionResult:
    source_id: str
    acquired: bool
    indexed_elements: int
    embedded_elements: int
    media_type: str | None
    file_sha256: str | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LiteratureIngestionReport:
    results: tuple[WorkIngestionResult, ...]
    acquired_works: int
    indexed_elements: int
    embedded_elements: int
    failed_works: int


class LiteratureEvidencePipeline:
    """Turn discovered scholarly works into citeable, indexed multimodal evidence.

    Pipeline: OA resolution/acquisition -> content hash -> layout-aware parse -> optional VLM
    enrichment -> persistent FTS/dense index. Every evidence element retains source + locator.
    Failures are per-work and never cause fabricated fallback content.
    """

    def __init__(
        self,
        *,
        resolver: FullTextResolver,
        index: PersistentEvidenceIndex,
        acquirer: SafeFullTextAcquirer | None = None,
        vision_provider: VisionProvider | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        embedding_model_key: str = "default",
        max_parallel: int = 4,
    ) -> None:
        if max_parallel < 1:
            raise ValueError("max_parallel must be positive")
        self.resolver = resolver
        self.index = index
        self.acquirer = acquirer or SafeFullTextAcquirer()
        self.vision_provider = vision_provider
        self.embedding_provider = embedding_provider
        self.embedding_model_key = embedding_model_key
        self.max_parallel = max_parallel

    async def ingest_works(
        self,
        works: Iterable[Work],
        *,
        output_dir: str | Path,
        limit: int | None = None,
    ) -> LiteratureIngestionReport:
        chosen = list(works)
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            chosen = chosen[:limit]
        sem = asyncio.Semaphore(self.max_parallel)

        async def one(work: Work) -> WorkIngestionResult:
            async with sem:
                try:
                    return await self.ingest_work(work, output_dir=output_dir)
                except Exception as exc:
                    return WorkIngestionResult(
                        canonical_work_key(work),
                        False,
                        0,
                        0,
                        None,
                        None,
                        (f"ingestion failed: {type(exc).__name__}: {exc}",),
                    )

        rows = tuple(await asyncio.gather(*(one(w) for w in chosen)))
        return LiteratureIngestionReport(
            rows,
            sum(r.acquired for r in rows),
            sum(r.indexed_elements for r in rows),
            sum(r.embedded_elements for r in rows),
            sum(not r.acquired for r in rows),
        )

    async def ingest_work(self, work: Work, *, output_dir: str | Path) -> WorkIngestionResult:
        root = Path(output_dir)
        raw_dir = root / "fulltext"
        asset_dir = root / "assets" / _safe_id(canonical_work_key(work))
        acquired = await self.acquirer.acquire(work, self.resolver, output_dir=raw_dir)
        if acquired is None:
            return WorkIngestionResult(
                canonical_work_key(work), False, 0, 0, None, None, ("no open full text resolved",)
            )
        elements, warnings = await self._parse(acquired, asset_dir=asset_dir)
        indexed = self.index.add(elements)
        embedded = 0
        if self.embedding_provider and elements:
            texts = [e.text for e in elements]
            vectors = await self.embedding_provider.embed(texts)
            if len(vectors) != len(elements):
                raise ValueError("embedding provider returned wrong number of vectors")
            for element, vector in zip(elements, vectors, strict=True):
                self.index.put_embedding(element, self.embedding_model_key, vector)
                embedded += 1
        return WorkIngestionResult(
            acquired.source_id,
            True,
            indexed,
            embedded,
            acquired.media_type,
            acquired.sha256,
            tuple(warnings),
        )

    async def _parse(
        self, acquired: AcquiredFullText, *, asset_dir: Path
    ) -> tuple[tuple[DocumentElement, ...], tuple[str, ...]]:
        if acquired.media_type == "application/pdf":
            parsed = parse_pdf_multimodal(acquired.source_id, acquired.path, asset_dir=asset_dir)
            if self.vision_provider and parsed.assets:
                parsed = await enrich_multimodal_assets(
                    parsed, vision_provider=self.vision_provider
                )
            return parsed.parsed.elements, parsed.parsed.warnings
        raw = acquired.path.read_text(encoding="utf-8", errors="replace")
        if acquired.media_type in {"text/html", "application/xhtml+xml"}:
            raw = _html_to_text(raw)
        return _chunk_text(acquired.source_id, raw), ()


def _html_to_text(raw: str) -> str:
    # We need retrievable prose, not a browser. Remove scripts/styles and tags without executing content.
    raw = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw)).strip()


def _chunk_text(
    source_id: str, text: str, *, target_chars: int = 4000
) -> tuple[DocumentElement, ...]:
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs and text.strip():
        paragraphs = [re.sub(r"\s+", " ", text).strip()]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for para in paragraphs:
        if current and size + len(para) > target_chars:
            chunks.append("\n\n".join(current))
            current = []
            size = 0
        current.append(para)
        size += len(para)
    if current:
        chunks.append("\n\n".join(current))
    return tuple(
        DocumentElement(
            source_id,
            f"fulltext:{i + 1}",
            Modality.TEXT,
            f"full text chunk {i + 1}",
            chunk,
            metadata={
                "fulltext": True,
                "content_sha256": hashlib.sha256(chunk.encode()).hexdigest(),
            },
        )
        for i, chunk in enumerate(chunks)
    )


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:100] or "source"
