from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .evidence import sha256_text


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str
    locator: str
    text: str
    digest: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def chunk_text(
    text: str, *, source_id: str, target_chars: int = 1800, overlap_chars: int = 220
) -> list[Chunk]:
    if target_chars < 200 or overlap_chars >= target_chars:
        raise ValueError("invalid chunk sizing")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buf = ""
    start_para = 1
    para_idx = 0
    for para_idx, para in enumerate(paragraphs, start=1):
        candidate = f"{buf}\n\n{para}".strip() if buf else para
        if buf and len(candidate) > target_chars:
            digest = sha256_text(buf)
            chunks.append(
                Chunk(
                    chunk_id=f"{source_id}:{len(chunks) + 1}:{digest[:10]}",
                    source_id=source_id,
                    locator=f"paragraphs {start_para}-{para_idx - 1}",
                    text=buf,
                    digest=digest,
                    metadata={},
                )
            )
            tail = buf[-overlap_chars:].strip()
            buf = f"{tail}\n\n{para}".strip() if tail else para
            start_para = para_idx
        else:
            buf = candidate
    if buf:
        digest = sha256_text(buf)
        chunks.append(
            Chunk(
                chunk_id=f"{source_id}:{len(chunks) + 1}:{digest[:10]}",
                source_id=source_id,
                locator=f"paragraphs {start_para}-{max(start_para, para_idx)}",
                text=buf,
                digest=digest,
                metadata={},
            )
        )
    return chunks


class LocalCorpus:
    """Deterministic local full-text index using SQLite FTS5.

    It is intentionally transparent and reproducible. Dense retrieval can be added behind the same
    interface, while FTS5 remains the lexical control arm for benchmark ablations.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._init_db()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, "
                "locator TEXT NOT NULL, text TEXT NOT NULL, digest TEXT NOT NULL, metadata_json TEXT NOT NULL)"
            )
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_id UNINDEXED, text, tokenize='unicode61')"
                )
            except sqlite3.OperationalError as exc:
                raise RuntimeError("SQLite FTS5 support is required for LocalCorpus") from exc

    def add_chunks(self, chunks: Iterable[Chunk]) -> int:
        added = 0
        with self.connect() as conn:
            for c in chunks:
                exists = conn.execute(
                    "SELECT 1 FROM chunks WHERE chunk_id=?", (c.chunk_id,)
                ).fetchone()
                if exists:
                    continue
                conn.execute(
                    "INSERT INTO chunks(chunk_id,source_id,locator,text,digest,metadata_json) VALUES (?,?,?,?,?,?)",
                    (
                        c.chunk_id,
                        c.source_id,
                        c.locator,
                        c.text,
                        c.digest,
                        json.dumps(c.metadata, sort_keys=True),
                    ),
                )
                conn.execute(
                    "INSERT INTO chunks_fts(chunk_id,text) VALUES (?,?)", (c.chunk_id, c.text)
                )
                added += 1
        return added

    def add_text(self, source_id: str, text: str, *, target_chars: int = 1800) -> int:
        return self.add_chunks(chunk_text(text, source_id=source_id, target_chars=target_chars))

    def add_file(self, source_id: str, path: str | Path) -> int:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md", ".rst", ".tex", ".csv", ".json"}:
            return self.add_text(source_id, path.read_text(encoding="utf-8", errors="replace"))
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("PDF ingestion requires `pip install scientistos[pdf]`") from exc
            chunks: list[Chunk] = []
            reader = PdfReader(str(path))
            for page_no, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                digest = sha256_text(text)
                if text.strip():
                    chunks.append(
                        Chunk(
                            chunk_id=f"{source_id}:p{page_no}:{digest[:10]}",
                            source_id=source_id,
                            locator=f"page {page_no}",
                            text=text,
                            digest=digest,
                            metadata={"page": page_no},
                        )
                    )
            return self.add_chunks(chunks)
        raise ValueError(f"unsupported corpus file type: {suffix}")

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        if limit < 1:
            return []
        # FTS5 syntax is powerful; quote user tokens to avoid accidental operators/injection.
        tokens = re.findall(r"[\w.%-]+", query, flags=re.UNICODE)
        if not tokens:
            return []
        safe_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens[:32])
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT c.*, bm25(chunks_fts) AS rank FROM chunks_fts "
                "JOIN chunks c ON c.chunk_id=chunks_fts.chunk_id WHERE chunks_fts MATCH ? "
                "ORDER BY rank ASC LIMIT ?",
                (safe_query, limit),
            ).fetchall()
        hits: list[SearchHit] = []
        for row in rows:
            rank = float(row["rank"])
            score = 1.0 / (1.0 + max(0.0, rank + 10.0)) if rank >= 0 else 1.0 / (1.0 + abs(rank))
            hits.append(
                SearchHit(
                    chunk=Chunk(
                        chunk_id=row["chunk_id"],
                        source_id=row["source_id"],
                        locator=row["locator"],
                        text=row["text"],
                        digest=row["digest"],
                        metadata=json.loads(row["metadata_json"]),
                    ),
                    score=score,
                )
            )
        return hits
