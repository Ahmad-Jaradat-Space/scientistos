from __future__ import annotations

import json
from dataclasses import dataclass

from ..models import NodeType
from ..store import GraphStore


@dataclass(frozen=True)
class ContextPacket:
    focus_ids: tuple[str, ...]
    node_ids: tuple[str, ...]
    text: str
    estimated_tokens: int
    truncated: bool


_PRIORITY = {
    NodeType.CLAIM.value: 0,
    NodeType.EVIDENCE.value: 1,
    NodeType.RESULT.value: 1,
    NodeType.HYPOTHESIS.value: 2,
    NodeType.ASSUMPTION.value: 2,
    NodeType.SOURCE.value: 3,
    NodeType.AUDIT.value: 3,
}


def materialize_context(
    store: GraphStore,
    focus_ids: list[str],
    *,
    max_depth: int = 2,
    token_budget: int = 8000,
) -> ContextPacket:
    if token_budget < 200 or max_depth < 0:
        raise ValueError("invalid context budget")
    seen: set[str] = set()
    queue: list[tuple[str, int]] = []
    for node_id in focus_ids:
        store.get_node(node_id)
        seen.add(node_id)
        queue.append((node_id, 0))
    candidates: list[tuple[int, int, str]] = []
    while queue:
        node_id, depth = queue.pop(0)
        node_type, _ = store.get_node(node_id)
        candidates.append((_PRIORITY.get(node_type.value, 5), depth, node_id))
        if depth >= max_depth:
            continue
        edges = [*store.neighbors(node_id), *store.incoming(node_id)]
        for edge in edges:
            nxt = str(edge.get("dst") or edge.get("src"))
            if nxt and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, depth + 1))
    candidates.sort()
    chunks: list[str] = []
    ids: list[str] = []
    used = 0
    truncated = False
    for _, _, node_id in candidates:
        node_type, payload = store.get_node(node_id)
        line = json.dumps(
            {"id": node_id, "type": node_type.value, "payload": payload},
            sort_keys=True,
            default=str,
        )
        estimate = max(1, len(line) // 4)
        if used + estimate > token_budget:
            truncated = True
            continue
        chunks.append(line)
        ids.append(node_id)
        used += estimate
    return ContextPacket(tuple(focus_ids), tuple(ids), "\n".join(chunks), used, truncated)
