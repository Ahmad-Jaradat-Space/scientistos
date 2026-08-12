from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ..providers.base import ModelProvider
from .literature import LiteratureBackend, Work, canonical_work_key
from .literature_v04 import RelevanceReranker


@dataclass(frozen=True)
class QueryFacet:
    name: str
    description: str
    queries: tuple[str, ...]
    required: bool = True


@dataclass(frozen=True)
class SearchCoverageReport:
    unique_works: int
    duplicate_observations: int
    singleton_works: int
    doubleton_works: int
    chao1_estimated_total: float
    estimated_recall: float
    facet_coverage: float
    recent_novelty_rate: float
    should_continue: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class DeepLiteratureResult:
    works: tuple[Work, ...]
    facets: tuple[QueryFacet, ...]
    executed_queries: tuple[str, ...]
    coverage: SearchCoverageReport
    rounds: int


class ScientificQueryDecomposer:
    """Create recall-oriented, contradiction-aware search facets from a research question."""

    def __init__(self, provider: ModelProvider | None = None):
        self.provider = provider

    async def decompose(self, question: str, *, max_facets: int = 8) -> tuple[QueryFacet, ...]:
        q = " ".join(question.split())
        if not self.provider:
            return self._fallback(q, max_facets=max_facets)
        system = (
            "Decompose a scientific literature question into orthogonal search facets. Return STRICT JSON "
            '{"facets":[{"name":str,"description":str,"queries":[str],"required":bool}]}. '
            "Include exact-topic, terminology/synonyms, methods, datasets/populations, competing explanations, "
            "negative/null evidence, reviews, and benchmark/SOTA facets when applicable. Queries must be concise "
            "scholarly search strings; do not invent citations."
        )
        raw = await self.provider.complete(
            system=system,
            user=json.dumps({"question": q, "max_facets": max_facets}, sort_keys=True),
            temperature=0.0,
        )
        p = _json(raw)
        rows = p.get("facets")
        if not isinstance(rows, list):
            raise ValueError("query decomposer must return facets list")
        out: list[QueryFacet] = []
        seen: set[str] = set()
        for row in rows[:max_facets]:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip()
            queries = tuple(_clean_query(str(x)) for x in row.get("queries", []) if str(x).strip())
            queries = tuple(x for x in dict.fromkeys(queries) if x)
            if not name or not queries or name.casefold() in seen:
                continue
            seen.add(name.casefold())
            out.append(
                QueryFacet(
                    name,
                    str(row.get("description") or ""),
                    queries,
                    bool(row.get("required", True)),
                )
            )
        if not out:
            return self._fallback(q, max_facets=max_facets)
        return tuple(out)

    @staticmethod
    def _fallback(q: str, *, max_facets: int) -> tuple[QueryFacet, ...]:
        rows = [
            QueryFacet("direct", "exact research question", (q,)),
            QueryFacet(
                "reviews",
                "secondary evidence and vocabulary",
                (f"{q} systematic review", f"{q} review"),
            ),
            QueryFacet(
                "methods",
                "methods used to study the question",
                (f"{q} methods", f"{q} methodology"),
            ),
            QueryFacet(
                "negative",
                "null, contradictory, and failed findings",
                (f"{q} null result", f"{q} limitations", f"{q} contradictory"),
            ),
            QueryFacet(
                "sota",
                "benchmark and state-of-the-art comparisons",
                (f"{q} benchmark", f"{q} state of the art"),
            ),
        ]
        return tuple(rows[:max_facets])


class DeepLiteratureSearcher:
    """Iterative multi-facet scientific search with capture-recapture completeness control.

    The Chao1 estimate is only a search-control diagnostic. It deliberately does not certify that a
    literature review is complete, but it is more informative than stopping after a fixed top-k.
    """

    def __init__(
        self,
        backends: Sequence[LiteratureBackend],
        *,
        decomposer: ScientificQueryDecomposer | None = None,
        reranker: RelevanceReranker | None = None,
    ) -> None:
        if not backends:
            raise ValueError("at least one literature backend required")
        self.backends = tuple(backends)
        self.decomposer = decomposer or ScientificQueryDecomposer()
        self.reranker = reranker

    async def search(
        self,
        question: str,
        *,
        max_rounds: int = 4,
        per_query_limit: int = 30,
        target_recall: float = 0.90,
        max_works: int = 500,
    ) -> DeepLiteratureResult:
        facets = await self.decomposer.decompose(question)
        executed: list[str] = []
        observations: Counter[str] = Counter()
        works: dict[str, Work] = {}
        round_new_rates: list[float] = []
        facet_hits: dict[str, bool] = {f.name: False for f in facets}

        for round_idx in range(max_rounds):
            # Round 0 executes the first query in each facet; later rounds broaden using remaining queries
            batch: list[tuple[str, str]] = []
            for facet in facets:
                if round_idx < len(facet.queries):
                    batch.append((facet.name, facet.queries[round_idx]))
            if not batch:
                break

            async def one(backend: LiteratureBackend, facet_name: str, query: str):
                try:
                    return facet_name, query, await backend.search(query, limit=per_query_limit)
                except Exception:
                    return facet_name, query, []

            rows = await asyncio.gather(*(one(b, f, q) for f, q in batch for b in self.backends))
            before = set(works)
            for facet_name, query, found in rows:
                if query not in executed:
                    executed.append(query)
                if found:
                    facet_hits[facet_name] = True
                for w in found:
                    key = canonical_work_key(w)
                    observations[key] += 1
                    prev = works.get(key)
                    if prev is None or _richness(w) > _richness(prev):
                        works[key] = w
            after = set(works)
            round_new_rates.append(len(after - before) / max(1, len(after)))
            report = _coverage(observations, facet_hits, round_new_rates[-1], target_recall)
            if (not report.should_continue and round_idx >= 1) or len(works) >= max_works:
                break

        ranked = list(works.values())
        if self.reranker and ranked:
            ranked = await self.reranker.rerank(question, ranked, top_k=min(max_works, len(ranked)))
        else:
            ranked.sort(
                key=lambda w: (_richness(w), int(w.citation_count or 0), int(w.year or 0)),
                reverse=True,
            )
        coverage = _coverage(
            observations, facet_hits, round_new_rates[-1] if round_new_rates else 1.0, target_recall
        )
        return DeepLiteratureResult(
            tuple(ranked[:max_works]), facets, tuple(executed), coverage, len(round_new_rates)
        )


def _coverage(
    observations: Counter[str],
    facet_hits: dict[str, bool],
    recent_new_rate: float,
    target_recall: float,
) -> SearchCoverageReport:
    n_obs = sum(observations.values())
    s_obs = len(observations)
    f1 = sum(1 for x in observations.values() if x == 1)
    f2 = sum(1 for x in observations.values() if x == 2)
    # Bias-corrected Chao1 when no doubletons are observed.
    unseen = (f1 * f1) / (2 * f2) if f2 > 0 else f1 * max(0, f1 - 1) / 2
    chao = float(s_obs + unseen)
    recall = float(s_obs / chao) if chao > 0 else 0.0
    required = [k for k, v in facet_hits.items()]
    facet_cov = sum(bool(facet_hits[k]) for k in required) / max(1, len(required))
    adjusted_recall = min(recall, facet_cov)
    should_continue = adjusted_recall < target_recall or recent_new_rate > 0.08
    warnings: list[str] = []
    if f2 == 0 and f1:
        warnings.append("Chao1 estimate is unstable because no doubletons were observed")
    if facet_cov < 1.0:
        warnings.append("one or more search facets produced no results")
    if adjusted_recall < target_recall:
        warnings.append("estimated search completeness is below the predeclared target")
    return SearchCoverageReport(
        unique_works=s_obs,
        duplicate_observations=max(0, n_obs - s_obs),
        singleton_works=f1,
        doubleton_works=f2,
        chao1_estimated_total=chao,
        estimated_recall=max(0.0, min(1.0, adjusted_recall)),
        facet_coverage=facet_cov,
        recent_novelty_rate=recent_new_rate,
        should_continue=should_continue,
        warnings=tuple(warnings),
    )


def _clean_query(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _richness(w: Work) -> int:
    return sum(bool(x) for x in (w.abstract, w.doi, w.url, w.authors, w.venue, w.open_access_url))


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
