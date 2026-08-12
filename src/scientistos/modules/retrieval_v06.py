from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from ..providers.base import ModelProvider
from .multimodal_rag import DocumentElement, Modality
from .semantic_retrieval_v04 import SemanticHybridRetriever


def _tok(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.casefold()))


def _jaccard(a: str, b: str) -> float:
    x, y = _tok(a), _tok(b)
    return len(x & y) / max(1, len(x | y))


@dataclass(frozen=True)
class QueryView:
    query: str
    kind: str  # original|facet|hyde|contradiction|numeric


@dataclass(frozen=True)
class FusedHit:
    element: DocumentElement
    score: float
    ranks: tuple[int, ...]
    query_kinds: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalAudit:
    query_views: tuple[QueryView, ...]
    unique_sources: int
    modality_counts: dict[str, int]
    duplicate_suppressed: int
    source_entropy: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class DeepRetrievalResult:
    hits: tuple[FusedHit, ...]
    audit: RetrievalAudit


class ScientificQueryExpander:
    """Generate orthogonal retrieval views without allowing generated text to become evidence."""

    def __init__(self, model: ModelProvider | None = None) -> None:
        self.model = model

    async def expand(self, query: str, *, max_views: int = 8) -> tuple[QueryView, ...]:
        base = [QueryView(query, "original")]
        if self.model is None:
            base += [
                QueryView(f"{query} mechanism method", "facet"),
                QueryView(f"{query} null contradictory limitations", "contradiction"),
                QueryView(f"{query} quantitative effect estimate confidence interval", "numeric"),
            ]
            return tuple(base[:max_views])
        raw = await self.model.complete(
            system=(
                'Create retrieval-only query views. Return STRICT JSON {"views":[{"query":str,"kind":"facet|hyde|contradiction|numeric"}]}. '
                "Include vocabulary variants, methods/population facets, a hypothetical ideal abstract (HyDE) phrased as search text, "
                "contradictory/null evidence, and quantitative/effect-estimate terminology. Never invent bibliographic facts."
            ),
            user=json.dumps({"query": query, "max_views": max_views - 1}, sort_keys=True),
            temperature=0.0,
        )
        v = raw.strip()
        if v.startswith("```"):
            v = "\n".join(v.splitlines()[1:-1]).strip()
        p = json.loads(v)
        seen = {query.casefold()}
        for row in p.get("views", []):
            if not isinstance(row, dict):
                continue
            q = " ".join(str(row.get("query", "")).split())
            kind = str(row.get("kind", "facet"))
            if kind not in {"facet", "hyde", "contradiction", "numeric"}:
                kind = "facet"
            if q and q.casefold() not in seen:
                seen.add(q.casefold())
                base.append(QueryView(q, kind))
            if len(base) >= max_views:
                break
        return tuple(base)


class ReciprocalRankFusionRetriever:
    """Multi-view retrieval with weighted RRF, source/modality diversity and near-duplicate suppression."""

    def __init__(
        self, retriever: SemanticHybridRetriever, *, expander: ScientificQueryExpander | None = None
    ) -> None:
        self.retriever = retriever
        self.expander = expander or ScientificQueryExpander()

    async def retrieve(
        self,
        query: str,
        *,
        limit: int = 20,
        per_view: int = 30,
        required_modalities: Sequence[Modality] = (),
        rrf_k: int = 60,
        duplicate_threshold: float = 0.90,
        source_cap: int = 5,
    ) -> DeepRetrievalResult:
        views = await self.expander.expand(query)
        results = await asyncio.gather(
            *[
                self.retriever.retrieve(
                    v.query,
                    limit=per_view,
                    candidate_pool=max(per_view * 2, 40),
                    required_modalities=tuple(required_modalities),
                )
                for v in views
            ]
        )
        fused: defaultdict[str, float] = defaultdict(float)
        ranks: defaultdict[str, list[int]] = defaultdict(list)
        kinds: defaultdict[str, set[str]] = defaultdict(set)
        by_id: dict[str, DocumentElement] = {}
        weights = {
            "original": 1.25,
            "facet": 1.0,
            "hyde": 0.85,
            "contradiction": 1.10,
            "numeric": 1.05,
        }
        for view, result in zip(views, results, strict=True):
            w = weights.get(view.kind, 1.0)
            for rank, hit in enumerate(result.hits, 1):
                eid = hit.element.element_id
                by_id[eid] = hit.element
                fused[eid] += w / (rrf_k + rank)
                ranks[eid].append(rank)
                kinds[eid].add(view.kind)

        ordered = sorted(fused, key=lambda x: fused[x], reverse=True)
        selected: list[FusedHit] = []
        source_counts: defaultdict[str, int] = defaultdict(int)
        duplicate_suppressed = 0

        # Guarantee required modalities if available.
        for m in dict.fromkeys(required_modalities):
            for eid in ordered:
                e = by_id[eid]
                if e.modality == m and source_counts[e.source_id] < source_cap:
                    selected.append(
                        FusedHit(e, fused[eid], tuple(ranks[eid]), tuple(sorted(kinds[eid])))
                    )
                    source_counts[e.source_id] += 1
                    break

        used = {x.element.element_id for x in selected}
        for eid in ordered:
            if len(selected) >= limit:
                break
            if eid in used:
                continue
            e = by_id[eid]
            if source_counts[e.source_id] >= source_cap:
                continue
            if any(_jaccard(e.text, x.element.text) >= duplicate_threshold for x in selected):
                duplicate_suppressed += 1
                continue
            selected.append(FusedHit(e, fused[eid], tuple(ranks[eid]), tuple(sorted(kinds[eid]))))
            source_counts[e.source_id] += 1

        counts: defaultdict[str, int] = defaultdict(int)
        for x in selected:
            counts[x.element.modality.value] += 1
        n = max(1, len(selected))
        probs = [c / n for c in source_counts.values()]
        entropy = -sum(p * math.log(p + 1e-12) for p in probs)
        max_entropy = math.log(max(1, len(source_counts)))
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        warnings: list[str] = []
        if len(source_counts) < 3 and len(selected) >= 6:
            warnings.append("retrieval context has low source diversity")
        if required_modalities and any(counts[m.value] == 0 for m in required_modalities):
            warnings.append("one or more required modalities could not be retrieved")
        return DeepRetrievalResult(
            tuple(selected),
            RetrievalAudit(
                views,
                len(source_counts),
                dict(counts),
                duplicate_suppressed,
                norm_entropy,
                tuple(warnings),
            ),
        )


def retrieval_fingerprint(result: DeepRetrievalResult) -> str:
    payload = [
        (h.element.element_id, round(h.score, 12), h.ranks, h.query_kinds) for h in result.hits
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
