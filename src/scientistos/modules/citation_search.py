from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .literature import Work, canonical_work_key


class CitationNeighborhoodBackend(Protocol):
    async def references(self, work: Work, limit: int = 20) -> list[Work]: ...
    async def citations(self, work: Work, limit: int = 20) -> list[Work]: ...


@dataclass(frozen=True)
class CitationPath:
    work: Work
    parent_key: str | None
    direction: str
    depth: int


@dataclass(frozen=True)
class CitationExpansion:
    paths: tuple[CitationPath, ...]
    unique_works: tuple[Work, ...]
    truncated: bool


async def expand_citation_graph(
    seeds: list[Work],
    backend: CitationNeighborhoodBackend,
    *,
    depth: int = 1,
    per_node_limit: int = 15,
    max_nodes: int = 200,
    include_citations: bool = True,
) -> CitationExpansion:
    if depth < 0 or per_node_limit < 1 or max_nodes < 1:
        raise ValueError("invalid citation expansion limits")
    seen: dict[str, Work] = {}
    queue: list[tuple[Work, int, str | None]] = []
    paths: list[CitationPath] = []
    for seed in seeds:
        key = canonical_work_key(seed)
        seen[key] = seed
        queue.append((seed, 0, None))
        paths.append(CitationPath(seed, None, "seed", 0))
    truncated = False
    while queue:
        work, d, _ = queue.pop(0)
        if d >= depth:
            continue
        neighborhoods = [("reference", await backend.references(work, per_node_limit))]
        if include_citations:
            neighborhoods.append(("citation", await backend.citations(work, per_node_limit)))
        for direction, neighbors in neighborhoods:
            for neighbor in neighbors:
                key = canonical_work_key(neighbor)
                if key in seen:
                    continue
                if len(seen) >= max_nodes:
                    truncated = True
                    return CitationExpansion(tuple(paths), tuple(seen.values()), truncated)
                seen[key] = neighbor
                parent = canonical_work_key(work)
                paths.append(CitationPath(neighbor, parent, direction, d + 1))
                queue.append((neighbor, d + 1, parent))
    return CitationExpansion(tuple(paths), tuple(seen.values()), truncated)
