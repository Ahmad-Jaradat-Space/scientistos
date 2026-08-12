import asyncio
import json

from scientistos.modules.literature import Work
from scientistos.modules.literature_v04 import FederatedIterativeSearcher, RelevanceReranker


class B:
    def __init__(self):
        self.n = 0

    async def search(self, q, limit=20):
        self.n += 1
        return [Work(str(i), f"{q} paper {i}", doi=f"10/x{i}", provider="x") for i in range(3)]


class P:
    async def complete(self, **kw):
        p = json.loads(kw["user"])
        return json.dumps(
            {
                "ranking": [
                    {"id": x["id"], "score": 1 - i * 0.1, "reason": "r"}
                    for i, x in enumerate(p["works"])
                ]
            }
        )


def test_iterative_and_rerank():
    async def go():
        b = B()
        r = await FederatedIterativeSearcher(b).search(["a", "a", "a"], min_rounds=2)
        assert r.stopped_by_saturation
        rr = await RelevanceReranker(P()).rerank("a", list(r.works), top_k=2)
        assert len(rr) == 2

    asyncio.run(go())
