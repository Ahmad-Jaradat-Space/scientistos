from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .multimodal_rag import DocumentElement, Modality


class PersistentEvidenceIndex:
    """SQLite/FTS5 evidence store with optional content-addressed dense-embedding cache."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS elements(
            element_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, modality TEXT NOT NULL, locator TEXT NOT NULL,
            text TEXT NOT NULL, page INTEGER, parent_id TEXT, metadata_json TEXT NOT NULL, digest TEXT NOT NULL)""")
        self.db.execute(
            'CREATE VIRTUAL TABLE IF NOT EXISTS elements_fts USING fts5(element_id UNINDEXED, text, tokenize="unicode61")'
        )
        self.db.execute("""CREATE TABLE IF NOT EXISTS embeddings(
            element_id TEXT NOT NULL, model_key TEXT NOT NULL, digest TEXT NOT NULL, dimension INTEGER NOT NULL,
            vector BLOB NOT NULL, PRIMARY KEY(element_id,model_key))""")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def add(self, elements: Iterable[DocumentElement]) -> int:
        count = 0
        with self.db:
            for e in elements:
                old = self.db.execute(
                    "SELECT digest FROM elements WHERE element_id=?", (e.element_id,)
                ).fetchone()
                if old and old[0] == e.digest:
                    continue
                self.db.execute(
                    """INSERT INTO elements(element_id,source_id,modality,locator,text,page,parent_id,metadata_json,digest)
                    VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(element_id) DO UPDATE SET source_id=excluded.source_id,modality=excluded.modality,
                    locator=excluded.locator,text=excluded.text,page=excluded.page,parent_id=excluded.parent_id,metadata_json=excluded.metadata_json,digest=excluded.digest""",
                    (
                        e.element_id,
                        e.source_id,
                        e.modality.value,
                        e.locator,
                        e.text,
                        e.page,
                        e.parent_id,
                        json.dumps(e.metadata, sort_keys=True, default=str),
                        e.digest,
                    ),
                )
                self.db.execute("DELETE FROM elements_fts WHERE element_id=?", (e.element_id,))
                self.db.execute(
                    "INSERT INTO elements_fts(element_id,text) VALUES(?,?)", (e.element_id, e.text)
                )
                self.db.execute(
                    "DELETE FROM embeddings WHERE element_id=? AND digest<>?",
                    (e.element_id, e.digest),
                )
                count += 1
        return count

    def get(self, element_id: str) -> DocumentElement:
        row = self.db.execute(
            "SELECT source_id,modality,locator,text,page,parent_id,metadata_json FROM elements WHERE element_id=?",
            (element_id,),
        ).fetchone()
        if not row:
            raise KeyError(element_id)
        return DocumentElement(
            row[0],
            element_id,
            Modality(row[1]),
            row[2],
            row[3],
            page=row[4],
            parent_id=row[5],
            metadata=json.loads(row[6]),
        )

    def all_elements(self) -> tuple[DocumentElement, ...]:
        ids = [r[0] for r in self.db.execute("SELECT element_id FROM elements ORDER BY element_id")]
        return tuple(self.get(x) for x in ids)

    def lexical_search(
        self, query: str, *, limit: int = 40
    ) -> tuple[tuple[DocumentElement, float], ...]:
        # FTS query is tokenized to avoid exposing raw user syntax to MATCH operators.
        import re

        toks = re.findall(r"[A-Za-z0-9_]+", query)
        if not toks:
            return ()
        match = " OR ".join(f'"{x}"' for x in toks[:40])
        rows = self.db.execute(
            "SELECT element_id,bm25(elements_fts) FROM elements_fts WHERE elements_fts MATCH ? ORDER BY bm25(elements_fts) LIMIT ?",
            (match, limit),
        ).fetchall()
        # SQLite BM25 is lower-is-better; expose a positive monotonically decreasing score.
        return tuple((self.get(eid), 1 / (1 + max(0, float(score)))) for eid, score in rows)

    def put_embedding(
        self, element: DocumentElement, model_key: str, vector: Iterable[float]
    ) -> None:
        arr = np.asarray(list(vector), dtype=np.float32)
        if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
            raise ValueError("finite 1-D embedding required")
        with self.db:
            self.db.execute(
                """INSERT INTO embeddings(element_id,model_key,digest,dimension,vector) VALUES(?,?,?,?,?)
                ON CONFLICT(element_id,model_key) DO UPDATE SET digest=excluded.digest,dimension=excluded.dimension,vector=excluded.vector""",
                (element.element_id, model_key, element.digest, int(arr.size), arr.tobytes()),
            )

    def get_embedding(self, element_id: str, model_key: str) -> np.ndarray | None:
        row = self.db.execute(
            """SELECT e.vector,e.dimension,e.digest,x.digest FROM embeddings e JOIN elements x ON x.element_id=e.element_id
            WHERE e.element_id=? AND e.model_key=?""",
            (element_id, model_key),
        ).fetchone()
        if not row or row[2] != row[3]:
            return None
        return np.frombuffer(row[0], dtype=np.float32, count=int(row[1])).astype(float, copy=True)

    def stats(self) -> dict[str, int]:
        elements = int(self.db.execute("SELECT COUNT(*) FROM elements").fetchone()[0])
        sources = int(
            self.db.execute("SELECT COUNT(DISTINCT source_id) FROM elements").fetchone()[0]
        )
        emb = int(self.db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
        return {"elements": elements, "sources": sources, "embeddings": emb}
