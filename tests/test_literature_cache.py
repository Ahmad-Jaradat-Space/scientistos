import asyncio

from scientistos.modules.literature import CachedLiteratureBackend, Work


class CountingBackend:
    def __init__(self):
        self.calls = 0

    async def search(self, query, limit=20):
        self.calls += 1
        return [Work("1", "A", doi="10/a", provider="fake", metadata={"x": 1})]


def test_literature_cache_freezes_response(tmp_path):
    raw = CountingBackend()
    cached = CachedLiteratureBackend(raw, str(tmp_path / "cache.db"))
    one = asyncio.run(cached.search("q", 5))
    two = asyncio.run(cached.search("q", 5))
    assert one == two
    assert raw.calls == 1
