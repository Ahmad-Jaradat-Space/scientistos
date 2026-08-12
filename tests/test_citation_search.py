import asyncio

from scientistos.modules.citation_search import expand_citation_graph
from scientistos.modules.literature import Work


class Graph:
    async def references(self, work, limit=20):
        if work.provider_id == "a":
            return [Work("b", "B", doi="10/b")]
        return []

    async def citations(self, work, limit=20):
        if work.provider_id == "a":
            return [Work("c", "C", doi="10/c")]
        return []


def test_citation_graph_expansion_tracks_paths():
    out = asyncio.run(expand_citation_graph([Work("a", "A", doi="10/a")], Graph(), depth=1))
    assert len(out.unique_works) == 3
    assert {p.direction for p in out.paths} == {"seed", "reference", "citation"}
