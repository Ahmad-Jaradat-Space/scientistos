from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .multimodal_rag import DocumentElement, Modality


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", text.casefold()))


@dataclass(frozen=True)
class RankedEvidence:
    element: DocumentElement
    score: float
    bm25: float
    dense: float
    rerank: float
    diversity_penalty: float = 0.0


@dataclass(frozen=True)
class SearchCompleteness:
    observed_sources: int
    observed_facets: int
    estimated_unseen_mass: float
    saturation: float
    should_continue: bool


class BM25Index:
    """Small deterministic BM25 index for scientific evidence elements."""

    def __init__(self, elements: Iterable[DocumentElement], *, k1: float = 1.5, b: float = 0.75):
        self.elements = tuple(elements)
        self.k1, self.b = k1, b
        self.docs = [_tokens(e.text) for e in self.elements]
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(set(doc))

    def score(self, query: str) -> dict[str, float]:
        q = _tokens(query)
        n = len(self.docs)
        out: dict[str, float] = {}
        for e, doc in zip(self.elements, self.docs, strict=True):
            tf = Counter(doc)
            score = 0.0
            for term in q:
                df = self.df.get(term, 0)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                f = tf.get(term, 0)
                denom = f + self.k1 * (1 - self.b + self.b * len(doc) / max(self.avgdl, 1e-9))
                if denom:
                    score += idf * (f * (self.k1 + 1)) / denom
            out[e.element_id] = score
        return out


def hashed_dense_vector(text: str, dimensions: int = 384) -> np.ndarray:
    """Dependency-light signed hashing vector, useful as a deterministic fallback embedding.

    A production semantic provider can supply real embeddings; this fallback guarantees the hybrid
    retriever never collapses to lexical-only behavior in offline/replay mode.
    """
    vec = np.zeros(dimensions, dtype=float)
    toks = _tokens(text)
    for tok in toks:
        h = hash(tok)
        idx = abs(h) % dimensions
        vec[idx] += 1.0 if (h & 1) else -1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else 0.0


class HybridScientificRetriever:
    """BM25 + dense + modality-aware + reranker-ready retriever.

    External semantic embeddings and reranker scores can be injected without changing the ranking
    contract. MMR-style diversity prevents a single paper/modality from occupying the context.
    """

    def __init__(self, elements: Iterable[DocumentElement]):
        self.elements = tuple(elements)
        self.by_id = {e.element_id: e for e in self.elements}
        if len(self.by_id) != len(self.elements):
            raise ValueError("duplicate element_id")
        self.bm25 = BM25Index(self.elements)
        self._fallback_vectors = {e.element_id: hashed_dense_vector(e.text) for e in self.elements}

    def retrieve(
        self,
        query: str,
        *,
        limit: int = 12,
        dense_scores: Mapping[str, float] | None = None,
        rerank_scores: Mapping[str, float] | None = None,
        required_modalities: Sequence[Modality] = (),
        source_cap: int = 4,
        lambda_diversity: float = 0.18,
    ) -> tuple[RankedEvidence, ...]:
        if limit < 1:
            raise ValueError("limit must be positive")
        bm = self.bm25.score(query)
        if dense_scores is None:
            qv = hashed_dense_vector(query)
            dense = {eid: cosine(qv, vec) for eid, vec in self._fallback_vectors.items()}
        else:
            dense = {eid: float(dense_scores.get(eid, 0.0)) for eid in self.by_id}
        rr = {eid: float((rerank_scores or {}).get(eid, 0.0)) for eid in self.by_id}

        def norm(values: Mapping[str, float]) -> dict[str, float]:
            vals = list(values.values())
            lo, hi = min(vals, default=0.0), max(vals, default=0.0)
            span = hi - lo
            return {k: ((v - lo) / span if span > 1e-12 else 0.0) for k, v in values.items()}

        nb, nd, nr = norm(bm), norm(dense), norm(rr)
        base = {eid: 0.42 * nb[eid] + 0.38 * nd[eid] + 0.20 * nr[eid] for eid in self.by_id}
        remaining = set(self.by_id)
        selected: list[RankedEvidence] = []
        source_counts: defaultdict[str, int] = defaultdict(int)

        # Satisfy explicit modality requirements first.
        for modality in dict.fromkeys(required_modalities):
            candidates = [eid for eid in remaining if self.by_id[eid].modality == modality]
            if candidates:
                eid = max(candidates, key=lambda x: base[x])
                e = self.by_id[eid]
                selected.append(RankedEvidence(e, base[eid], bm[eid], dense[eid], rr[eid]))
                source_counts[e.source_id] += 1
                remaining.remove(eid)

        while remaining and len(selected) < limit:
            best: tuple[float, str, float] | None = None
            for eid in remaining:
                e = self.by_id[eid]
                if source_counts[e.source_id] >= source_cap:
                    continue
                penalty = 0.0
                if selected:
                    ev = self._fallback_vectors[eid]
                    max_sim = max(
                        cosine(ev, self._fallback_vectors[s.element.element_id]) for s in selected
                    )
                    same_source = max(
                        (1.0 if s.element.source_id == e.source_id else 0.0) for s in selected
                    )
                    same_modality = max(
                        (1.0 if s.element.modality == e.modality else 0.0) for s in selected
                    )
                    penalty = lambda_diversity * (
                        0.55 * max_sim + 0.25 * same_source + 0.20 * same_modality
                    )
                score = base[eid] - penalty
                if best is None or score > best[0]:
                    best = (score, eid, penalty)
            if best is None:
                break
            score, eid, penalty = best
            e = self.by_id[eid]
            selected.append(RankedEvidence(e, score, bm[eid], dense[eid], rr[eid], penalty))
            source_counts[e.source_id] += 1
            remaining.remove(eid)
        return tuple(selected)


def estimate_search_completeness(
    ranked_result_source_sets: Sequence[set[str]],
    *,
    facet_coverage: Mapping[str, bool] | None = None,
    stop_threshold: float = 0.90,
) -> SearchCompleteness:
    """Capture-recapture-inspired saturation estimate for iterative literature search.

    This is a search-control diagnostic, not proof that the literature is complete.
    """
    if not ranked_result_source_sets:
        return SearchCompleteness(0, 0, 1.0, 0.0, True)
    union = set().union(*ranked_result_source_sets)
    recent = ranked_result_source_sets[-1]
    prior = (
        set().union(*ranked_result_source_sets[:-1])
        if len(ranked_result_source_sets) > 1
        else set()
    )
    novelty_rate = len(recent - prior) / max(1, len(recent))
    # Saturation increases as repeated searches stop finding unseen sources.
    saturation = max(0.0, min(1.0, 1.0 - novelty_rate))
    facets = facet_coverage or {}
    facet_ratio = sum(bool(v) for v in facets.values()) / max(1, len(facets)) if facets else 1.0
    saturation *= facet_ratio
    unseen = 1.0 - saturation
    return SearchCompleteness(
        len(union),
        sum(bool(v) for v in facets.values()),
        unseen,
        saturation,
        saturation < stop_threshold,
    )


def pseudo_relevance_expansion(query: str, top_texts: Sequence[str], *, max_terms: int = 6) -> str:
    base = set(_tokens(query))
    counts: Counter[str] = Counter()
    for text in top_texts:
        counts.update(tok for tok in _tokens(text) if tok not in base and len(tok) > 3)
    extras = [term for term, _ in counts.most_common(max_terms)]
    return " ".join([query, *extras]).strip()
