from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum


class Modality(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    EQUATION = "equation"
    CAPTION = "caption"


@dataclass(frozen=True)
class DocumentElement:
    source_id: str
    element_id: str
    modality: Modality
    locator: str
    text: str
    page: int | None = None
    parent_id: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RetrievalHit:
    element: DocumentElement
    score: float
    lexical_rank: int | None = None
    semantic_rank: int | None = None
    modality_rank: int | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvidenceBundle:
    query: str
    hits: tuple[RetrievalHit, ...]
    modality_coverage: tuple[Modality, ...]
    source_coverage: int

    @property
    def has_visual_evidence(self) -> bool:
        return any(m in {Modality.TABLE, Modality.FIGURE} for m in self.modality_coverage)


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-zA-Z0-9]+", text.casefold()))


def lexical_score(query: str, text: str) -> float:
    q = set(tokenize(query))
    t = set(tokenize(text))
    if not q or not t:
        return 0.0
    return len(q & t) / math.sqrt(len(q) * len(t))


def reciprocal_rank_fusion(
    rankings: Iterable[list[DocumentElement]], *, k: int = 60
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item.element_id] = scores.get(item.element_id, 0.0) + 1.0 / (k + rank)
    return scores


class MultimodalFusionRetriever:
    """Deterministic multimodal fusion layer.

    It keeps modality-specific rankings separate and fuses them late. This avoids treating a chart,
    equation, and paragraph as though they were interchangeable points in one embedding space.
    An external semantic ranker can be supplied as an ordered list; the core remains reproducible.
    """

    def __init__(self, elements: Iterable[DocumentElement]):
        self.elements = tuple(elements)
        if len({e.element_id for e in self.elements}) != len(self.elements):
            raise ValueError("element_id must be unique")

    def retrieve(
        self,
        query: str,
        *,
        limit: int = 10,
        semantic_ranking: list[str] | None = None,
        require_modalities: Iterable[Modality] = (),
        max_per_source: int = 4,
    ) -> EvidenceBundle:
        if limit < 1 or max_per_source < 1:
            raise ValueError("invalid retrieval limits")
        lexical = sorted(self.elements, key=lambda e: lexical_score(query, e.text), reverse=True)
        modality_rankings: list[list[DocumentElement]] = []
        for modality in Modality:
            subset = [e for e in self.elements if e.modality == modality]
            subset.sort(key=lambda e: lexical_score(query, e.text), reverse=True)
            if subset:
                modality_rankings.append(subset)
        rankings = [lexical, *modality_rankings]
        semantic_rank: dict[str, int] = {}
        if semantic_ranking:
            by_id = {e.element_id: e for e in self.elements}
            ordered = [by_id[x] for x in semantic_ranking if x in by_id]
            if ordered:
                rankings.append(ordered)
                semantic_rank = {x.element_id: i for i, x in enumerate(ordered, start=1)}
        fused = reciprocal_rank_fusion(rankings)
        lex_rank = {x.element_id: i for i, x in enumerate(lexical, start=1)}
        mod_rank: dict[str, int] = {}
        for ranking in modality_rankings:
            for i, x in enumerate(ranking, start=1):
                mod_rank[x.element_id] = i

        # Source diversity prevents one long paper from crowding out independent evidence.
        candidates = sorted(self.elements, key=lambda e: fused.get(e.element_id, 0.0), reverse=True)
        selected: list[DocumentElement] = []
        source_counts: dict[str, int] = {}

        required = tuple(dict.fromkeys(require_modalities))
        for modality in required:
            candidate = next((x for x in candidates if x.modality == modality), None)
            if candidate and candidate not in selected:
                selected.append(candidate)
                source_counts[candidate.source_id] = source_counts.get(candidate.source_id, 0) + 1

        for item in candidates:
            if len(selected) >= limit:
                break
            if item in selected or source_counts.get(item.source_id, 0) >= max_per_source:
                continue
            selected.append(item)
            source_counts[item.source_id] = source_counts.get(item.source_id, 0) + 1

        hits = tuple(
            RetrievalHit(
                element=e,
                score=fused.get(e.element_id, 0.0),
                lexical_rank=lex_rank.get(e.element_id),
                semantic_rank=semantic_rank.get(e.element_id),
                modality_rank=mod_rank.get(e.element_id),
                reasons=("late-fusion", f"modality:{e.modality.value}"),
            )
            for e in selected[:limit]
        )
        return EvidenceBundle(
            query=query,
            hits=hits,
            modality_coverage=tuple(
                sorted({h.element.modality for h in hits}, key=lambda x: x.value)
            ),
            source_coverage=len({h.element.source_id for h in hits}),
        )


def link_caption_and_visual(elements: Iterable[DocumentElement]) -> tuple[tuple[str, str], ...]:
    """Return explicit caption->visual links when parent_id is declared."""
    by_id = {e.element_id: e for e in elements}
    links: list[tuple[str, str]] = []
    for e in elements:
        if e.modality == Modality.CAPTION and e.parent_id in by_id:
            parent = by_id[e.parent_id]
            if parent.modality in {Modality.FIGURE, Modality.TABLE}:
                links.append((e.element_id, parent.element_id))
    return tuple(links)
