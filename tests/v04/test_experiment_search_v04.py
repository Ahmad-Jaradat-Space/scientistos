import asyncio

from scientistos.modules.experiment_search import ObjectiveScore
from scientistos.modules.experiment_search_v04 import parallel_best_first_search


def test_parallel_best_first():
    async def mut(x, n):
        return [x + i + 1 for i in range(n)]

    async def ev(x):
        return ObjectiveScore(float(x), validity=1, cost=1)

    async def go():
        r = await parallel_best_first_search(
            0, mut, ev, iterations=4, workers=2, branching=2, budget=7
        )
        assert r.best_score.primary > 0 and r.cost_spent <= 7

    asyncio.run(go())
