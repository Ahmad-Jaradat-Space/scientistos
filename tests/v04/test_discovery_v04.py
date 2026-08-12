import asyncio

from scientistos.modules.discovery_v04 import (
    KnowledgeItem,
    SearchTask,
    WorldModel,
    load_checkpoint,
    parallel_experiment_search,
    save_checkpoint,
)
from scientistos.modules.experiment_search import ObjectiveScore


def test_parallel_scheduler_and_world(tmp_path):
    async def ev(x):
        return ObjectiveScore(float(x), validity=1, cost=1)

    async def go():
        r = await parallel_experiment_search(
            [SearchTask(str(i), i, 1 + i, 0.5, 1) for i in range(5)], ev, budget=3, workers=2
        )
        assert len(r.completed) == 3 and r.spent == 3

    asyncio.run(go())
    w = WorldModel()
    w.update(KnowledgeItem("H1", "uncertain", "x", 0.5))
    save_checkpoint(w, tmp_path / "w.json")
    assert load_checkpoint(tmp_path / "w.json").items["H1"].status == "uncertain"
