import asyncio

from scientistos.modules.experiment_search import ObjectiveScore
from scientistos.modules.experiment_search_v05 import (
    AdaptiveExperimentSearcher,
    SearchBudget,
    canonical_fingerprint,
)


async def mutator(x, n):
    return [x + i + 1 for i in range(n)]


async def evaluator(x, fidelity):
    # Optimum at x=7, higher fidelity is more expensive but less noisy in this toy objective.
    primary = 10 - abs(7 - x) - 1 / fidelity
    return ObjectiveScore(primary=primary, validity=1.0, cost=0.1 * fidelity)


def test_adaptive_search_finds_better_candidate_and_promotes():
    searcher = AdaptiveExperimentSearcher(
        mutator=mutator, evaluator=evaluator, workers=3, branching=3, promotion_fraction=0.5
    )
    trace = asyncio.run(
        searcher.search(
            0, SearchBudget(max_cost=20, max_evaluations=40, fidelities=(1, 2, 4), patience=10)
        )
    )
    assert trace.best_score.primary > 8
    assert trace.unique_candidates > 2
    assert any(r.fidelity > 1 for r in trace.records)


def test_duplicate_candidates_are_suppressed():
    async def dup(x, n):
        return [x + 1] * n

    s = AdaptiveExperimentSearcher(mutator=dup, evaluator=evaluator, branching=5)
    trace = asyncio.run(
        s.search(0, SearchBudget(max_cost=5, max_evaluations=10, fidelities=(1,), patience=3))
    )
    fps = [r.fingerprint for r in trace.records]
    assert len(fps) == len(set(fps))


def test_fingerprint_is_canonical_for_dict_order():
    assert canonical_fingerprint({"a": 1, "b": 2}) == canonical_fingerprint({"b": 2, "a": 1})
