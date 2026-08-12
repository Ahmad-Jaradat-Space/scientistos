import asyncio

from scientistos.modules.literature import Work
from scientistos.modules.literature_v05 import DeepLiteratureSearcher, ScientificQueryDecomposer


class FakeBackend:
    def __init__(self, mapping):
        self.mapping = mapping

    async def search(self, query, limit=20):
        return self.mapping.get(query, [])[:limit]


def w(i):
    return Work(str(i), f"Paper {i}", year=2025, doi=f"10.1/{i}", abstract="x")


def test_fallback_decomposer_has_negative_and_sota_facets():
    facets = asyncio.run(ScientificQueryDecomposer().decompose("effect of X on Y"))
    names = {f.name for f in facets}
    assert {"direct", "negative", "sota"}.issubset(names)


def test_deep_search_estimates_coverage_and_deduplicates():
    q = "Q"
    dec = ScientificQueryDecomposer()
    facets = asyncio.run(dec.decompose(q))
    mapping = {}
    # overlapping results across facets/providers produce singleton/doubleton structure
    for i, f in enumerate(facets):
        mapping[f.queries[0]] = [w(1), w(2 + i), w(3 + i)]
        if len(f.queries) > 1:
            mapping[f.queries[1]] = [w(1), w(2 + i)]
    result = asyncio.run(
        DeepLiteratureSearcher([FakeBackend(mapping), FakeBackend(mapping)], decomposer=dec).search(
            q, max_rounds=2, target_recall=0.5
        )
    )
    keys = {x.doi for x in result.works}
    assert len(keys) == len(result.works)
    assert result.coverage.unique_works >= 3
    assert result.coverage.duplicate_observations > 0
    assert 0 <= result.coverage.estimated_recall <= 1


def test_search_does_not_claim_completeness_from_one_round():
    q = "Q"
    dec = ScientificQueryDecomposer()
    facets = asyncio.run(dec.decompose(q))
    mapping = {f.queries[0]: [w(i + 10)] for i, f in enumerate(facets)}
    result = asyncio.run(
        DeepLiteratureSearcher([FakeBackend(mapping)], decomposer=dec).search(
            q, max_rounds=1, target_recall=0.95
        )
    )
    assert result.coverage.should_continue
