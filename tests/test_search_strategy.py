import asyncio

from scientistos.modules.literature import Work
from scientistos.modules.search_strategy import default_search_plan, execute_search_plan


class FakeA:
    async def search(self, query: str, limit: int = 20):
        return [Work(provider_id="1", title="Paper A", doi="10.1/a", provider="a")]


class FakeB:
    async def search(self, query: str, limit: int = 20):
        return [
            Work(
                provider_id="2",
                title="Paper A",
                doi="https://doi.org/10.1/A",
                provider="b",
                abstract="more",
            ),
            Work(provider_id="3", title="Paper B", doi="10.1/b", provider="b"),
        ]


def test_multisource_search_deduplicates_and_tracks_coverage():
    plan = default_search_plan("source structure in VGOS", facets=["group delay"])
    report = asyncio.run(execute_search_plan(plan, [FakeA(), FakeB()], per_query_limit=5))
    assert {w.doi for w in report.works} == {"https://doi.org/10.1/A", "10.1/b"} or len(
        report.works
    ) == 2
    assert report.duplicates_removed > 0
    assert report.search_coverage > 0
    assert len(report.provider_names) == 2
