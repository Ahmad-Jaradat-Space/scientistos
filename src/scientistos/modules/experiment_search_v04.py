from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from .experiment_search import ObjectiveScore

T = TypeVar("T")


@dataclass
class BFNode(Generic[T]):
    candidate: T
    score: ObjectiveScore
    parent: int | None
    depth: int
    visits: int = 1
    failures: int = 0


@dataclass(frozen=True)
class ParallelBestFirstResult(Generic[T]):
    best: T
    best_score: ObjectiveScore
    nodes: tuple[BFNode[T], ...]
    failed_evaluations: int
    cost_spent: float


async def parallel_best_first_search(
    root: T,
    mutator: Callable[[T, int], Awaitable[list[T]]],
    evaluator: Callable[[T], Awaitable[ObjectiveScore]],
    *,
    iterations: int = 20,
    workers: int = 4,
    branching: int = 3,
    budget: float = float("inf"),
    exploration: float = 0.6,
    cost_weight: float = 0.02,
    validity_floor: float = 0.5,
) -> ParallelBestFirstResult[T]:
    root_score = await evaluator(root)
    nodes = [BFNode(root, root_score, None, 0)]
    spent = root_score.cost
    failed = 0
    sem = asyncio.Semaphore(workers)

    async def ev(c: T):
        async with sem:
            try:
                return await evaluator(c), None
            except Exception as e:
                return None, e

    for _ in range(iterations):
        if spent >= budget:
            break
        total = sum(n.visits for n in nodes)

        def acq(i: int) -> float:
            n = nodes[i]
            utility = n.score.utility(cost_weight=cost_weight)
            bonus = exploration * math.sqrt(math.log(total + 1) / n.visits)
            fail_penalty = 0.15 * n.failures
            return utility + bonus - fail_penalty

        parent_i = max(range(len(nodes)), key=acq)
        parent = nodes[parent_i]
        children = await mutator(parent.candidate, branching)
        rows = await asyncio.gather(*(ev(c) for c in children))
        for c, (score, err) in zip(children, rows, strict=True):
            if err is not None:
                failed += 1
                parent.failures += 1
                continue
            assert score is not None
            if score.validity < validity_floor:
                failed += 1
                parent.failures += 1
                continue
            if spent + score.cost > budget:
                continue
            spent += score.cost
            nodes.append(BFNode(c, score, parent_i, parent.depth + 1))
            cur = parent_i
            while cur is not None:
                nodes[cur].visits += 1
                cur = nodes[cur].parent
    best = max(nodes, key=lambda n: n.score.utility(cost_weight=cost_weight))
    return ParallelBestFirstResult(best.candidate, best.score, tuple(nodes), failed, spent)
