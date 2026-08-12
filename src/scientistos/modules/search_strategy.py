from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass

from .literature import LiteratureBackend, Work, canonical_work_key


@dataclass(frozen=True)
class SearchQuery:
    query: str
    purpose: str
    depth: int = 0
    parent: str | None = None


@dataclass(frozen=True)
class SearchPlan:
    research_question: str
    queries: tuple[SearchQuery, ...]
    expected_facets: tuple[str, ...] = ()
    max_rounds: int = 2


@dataclass(frozen=True)
class SearchRunReport:
    works: tuple[Work, ...]
    executed_queries: tuple[SearchQuery, ...]
    query_yield: dict[str, int]
    provider_names: tuple[str, ...]
    duplicates_removed: int
    search_coverage: float
    warnings: tuple[str, ...] = ()


def default_search_plan(question: str, *, facets: Iterable[str] = ()) -> SearchPlan:
    cleaned = " ".join(question.split())
    qs = [SearchQuery(cleaned, "direct question", 0)]
    for facet in facets:
        facet = facet.strip()
        if facet:
            qs.append(SearchQuery(f"{cleaned} {facet}", f"facet: {facet}", 0, cleaned))
    # These are deliberately generic recall-oriented query perturbations, not claims of completeness.
    qs.extend(
        [
            SearchQuery(
                f"{cleaned} systematic review", "secondary evidence / terminology expansion", 0
            ),
            SearchQuery(f"{cleaned} benchmark comparison", "state-of-the-art comparison", 0),
            SearchQuery(
                f"{cleaned} limitations failure modes", "contradictory and negative evidence", 0
            ),
        ]
    )
    # stable dedupe
    seen: set[str] = set()
    unique = []
    for q in qs:
        k = q.query.casefold()
        if k not in seen:
            seen.add(k)
            unique.append(q)
    return SearchPlan(
        research_question=cleaned, queries=tuple(unique), expected_facets=tuple(facets)
    )


async def execute_search_plan(
    plan: SearchPlan,
    backends: list[LiteratureBackend],
    *,
    per_query_limit: int = 20,
    total_limit: int = 200,
) -> SearchRunReport:
    if not backends:
        raise ValueError("at least one literature backend is required")

    async def one(
        backend: LiteratureBackend, q: SearchQuery
    ) -> tuple[str, SearchQuery, list[Work]]:
        name = backend.__class__.__name__
        try:
            return name, q, await backend.search(q.query, limit=per_query_limit)
        except Exception:
            # A failed provider is recorded as zero yield. Search robustness should come from redundancy.
            return name, q, []

    tasks = [one(b, q) for b in backends for q in plan.queries]
    results = await asyncio.gather(*tasks)
    merged: dict[str, Work] = {}
    raw_count = 0
    yields: dict[str, int] = {q.query: 0 for q in plan.queries}
    providers: set[str] = set()
    successful_provider_pairs = 0
    for provider, q, works in results:
        providers.add(provider)
        raw_count += len(works)
        yields[q.query] += len(works)
        if works:
            successful_provider_pairs += 1
        for work in works:
            key = canonical_work_key(work)
            old = merged.get(key)
            if old is None or _richness(work) > _richness(old):
                merged[key] = work
    ranked = sorted(merged.values(), key=_work_priority, reverse=True)[:total_limit]

    query_success = sum(1 for q in plan.queries if yields[q.query] > 0) / max(1, len(plan.queries))
    provider_success = successful_provider_pairs / max(1, len(tasks))
    provider_diversity = min(1.0, len(providers) / 3.0)
    # This is a coverage PROXY, not corpus recall. Naming matters because true recall needs a gold set.
    coverage = max(
        0.0, min(0.95, 0.5 * query_success + 0.3 * provider_success + 0.2 * provider_diversity)
    )
    warnings: list[str] = []
    if coverage < 0.7:
        warnings.append(
            "search coverage proxy is below 0.70; do not make a strong novelty/completeness claim"
        )
    if len(providers) < 2:
        warnings.append("single-provider search is vulnerable to indexing blind spots")
    return SearchRunReport(
        works=tuple(ranked),
        executed_queries=plan.queries,
        query_yield=yields,
        provider_names=tuple(sorted(providers)),
        duplicates_removed=max(0, raw_count - len(merged)),
        search_coverage=coverage,
        warnings=tuple(warnings),
    )


def _richness(work: Work) -> int:
    return sum(
        bool(x)
        for x in (work.abstract, work.doi, work.url, work.authors, work.venue, work.open_access_url)
    )


def _work_priority(work: Work) -> tuple[int, int, int]:
    return (int(work.retracted is False), int(work.citation_count or 0), int(work.year or 0))
