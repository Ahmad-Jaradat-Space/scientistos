from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .models import NodeType, RelationType


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class GraphStore:
    """SQLite-backed scientific graph with a tamper-evident append-only event chain."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    node_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS edges (
                    src TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (src, relation, dst),
                    FOREIGN KEY(src) REFERENCES nodes(id),
                    FOREIGN KEY(dst) REFERENCES nodes(id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def _append_event(
        self, conn: sqlite3.Connection, event_type: str, payload: dict[str, Any]
    ) -> str:
        row = conn.execute("SELECT event_hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = row["event_hash"] if row else "GENESIS"
        body = canonical_json(
            {"event_type": event_type, "payload": payload, "prev_hash": prev_hash}
        )
        event_hash = sha256_text(body)
        conn.execute(
            "INSERT INTO events(event_type,payload_json,prev_hash,event_hash) VALUES (?,?,?,?)",
            (event_type, canonical_json(payload), prev_hash, event_hash),
        )
        return event_hash

    def put_node(self, node_type: NodeType, node: BaseModel) -> None:
        payload = node.model_dump(mode="json")
        with self.connect() as conn:
            if conn.execute("SELECT 1 FROM nodes WHERE id=?", (node.id,)).fetchone():
                raise ValueError(f"node already exists: {node.id}; scientific nodes are immutable")
            conn.execute(
                "INSERT INTO nodes(id,node_type,payload_json,created_at) VALUES (?,?,?,?)",
                (node.id, node_type.value, canonical_json(payload), str(payload["created_at"])),
            )
            self._append_event(conn, "node_created", {"id": node.id, "node_type": node_type.value})

    def get_node(self, node_id: str) -> tuple[NodeType, dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT node_type,payload_json FROM nodes WHERE id=?", (node_id,)
            ).fetchone()
        if not row:
            raise KeyError(node_id)
        return NodeType(row["node_type"]), json.loads(row["payload_json"])

    def add_edge(
        self,
        src: str,
        relation: RelationType,
        dst: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        metadata = metadata or {}
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO edges(src,relation,dst,metadata_json) VALUES (?,?,?,?)",
                (src, relation.value, dst, canonical_json(metadata)),
            )
            self._append_event(
                conn,
                "edge_created",
                {"src": src, "relation": relation.value, "dst": dst, "metadata": metadata},
            )

    def neighbors(self, node_id: str, relation: RelationType | None = None) -> list[dict[str, Any]]:
        query = "SELECT relation,dst,metadata_json FROM edges WHERE src=?"
        args: list[Any] = [node_id]
        if relation:
            query += " AND relation=?"
            args.append(relation.value)
        with self.connect() as conn:
            rows = conn.execute(query, args).fetchall()
        return [
            {"relation": r["relation"], "dst": r["dst"], "metadata": json.loads(r["metadata_json"])}
            for r in rows
        ]

    def incoming(self, node_id: str, relation: RelationType | None = None) -> list[dict[str, Any]]:
        query = "SELECT src,relation,metadata_json FROM edges WHERE dst=?"
        args: list[Any] = [node_id]
        if relation:
            query += " AND relation=?"
            args.append(relation.value)
        with self.connect() as conn:
            rows = conn.execute(query, args).fetchall()
        return [
            {"src": r["src"], "relation": r["relation"], "metadata": json.loads(r["metadata_json"])}
            for r in rows
        ]

    def list_nodes(self, node_type: NodeType | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if node_type:
                rows = conn.execute(
                    "SELECT id,node_type,payload_json FROM nodes WHERE node_type=? ORDER BY created_at",
                    (node_type.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id,node_type,payload_json FROM nodes ORDER BY created_at"
                ).fetchall()
        return [
            {"id": r["id"], "node_type": r["node_type"], "payload": json.loads(r["payload_json"])}
            for r in rows
        ]

    def event_chain_head(self) -> str:
        with self.connect() as conn:
            row = conn.execute("SELECT event_hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return str(row["event_hash"]) if row else "GENESIS"

    def graph_digest(self) -> str:
        snapshot = {
            "nodes": self.list_nodes(),
            "edges": self.list_edges(),
            "event_chain_head": self.event_chain_head(),
        }
        return sha256_text(canonical_json(snapshot))

    def list_edges(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT src,relation,dst,metadata_json FROM edges ORDER BY src,relation,dst"
            ).fetchall()
        return [
            {
                "src": r["src"],
                "relation": r["relation"],
                "dst": r["dst"],
                "metadata": json.loads(r["metadata_json"]),
            }
            for r in rows
        ]

    def export_snapshot(self, path: str | Path) -> Path:
        path = Path(path)
        payload = {
            "schema": "scientistos-graph-snapshot/0.2",
            "nodes": self.list_nodes(),
            "edges": self.list_edges(),
            "event_chain_head": self.event_chain_head(),
        }
        payload["graph_digest"] = sha256_text(canonical_json(payload))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        return path

    def verify_event_chain(self) -> tuple[bool, str | None]:
        prev = "GENESIS"
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT seq,event_type,payload_json,prev_hash,event_hash FROM events ORDER BY seq"
            ).fetchall()
        for row in rows:
            payload = json.loads(row["payload_json"])
            if row["prev_hash"] != prev:
                return False, f"event {row['seq']} has invalid previous hash"
            body = canonical_json(
                {"event_type": row["event_type"], "payload": payload, "prev_hash": row["prev_hash"]}
            )
            expected = sha256_text(body)
            if expected != row["event_hash"]:
                return False, f"event {row['seq']} hash mismatch"
            prev = row["event_hash"]
        return True, None
