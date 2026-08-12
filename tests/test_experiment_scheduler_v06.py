import pytest

from scientistos.modules.experiment_scheduler_v06 import *


@pytest.mark.asyncio
async def test_hyperband_promotes_best():
    async def ev(x, f):
        return (x * f, 1.0, f)

    s = AsyncHyperbandScheduler(ev, fidelities=(0.25, 0.5, 1), eta=2, max_concurrency=2, budget=100)
    trials, summary = await s.run([1, 2, 3, 4])
    assert summary.best_trial_id == "t3"
    assert any(t.fidelity == 1 for t in trials)


@pytest.mark.asyncio
async def test_invalid_high_score_not_best():
    async def ev(x, f):
        return (100 if x == 1 else 2, 0.2 if x == 1 else 1, 1)

    s = AsyncHyperbandScheduler(ev, fidelities=(1,), min_validity=0.8)
    _, summary = await s.run([1, 2])
    assert summary.best_trial_id == "t1"  # candidate 2 has trial_id t1
