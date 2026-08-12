from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Generic, Protocol, TypeVar

T = TypeVar("T")


class CandidateGenerator(Protocol[T]):
    def mutate(self, candidate: T, n: int) -> list[T]: ...


class ObjectiveEvaluator(Protocol[T]):
    def evaluate(self, candidate: T) -> float: ...


@dataclass(frozen=True)
class SearchRecord(Generic[T]):
    candidate: T
    score: float
    generation: int
    parent_index: int | None = None


def evolutionary_search(
    seeds: list[T],
    generator: CandidateGenerator[T],
    evaluator: ObjectiveEvaluator[T],
    *,
    generations: int = 3,
    children_per_parent: int = 3,
    keep: int = 4,
) -> list[SearchRecord[T]]:
    """Small objective-first evolutionary loop.

    This intentionally requires an external evaluator. It does not use an LLM's self-preference
    as the optimization target when an executable metric exists.
    """
    records = [SearchRecord(s, evaluator.evaluate(s), 0, None) for s in seeds]
    frontier = sorted(records, key=lambda r: r.score, reverse=True)[:keep]
    for generation in range(1, generations + 1):
        children: list[SearchRecord[T]] = []
        for parent_idx, parent in enumerate(frontier):
            for child in generator.mutate(parent.candidate, children_per_parent):
                children.append(
                    SearchRecord(child, evaluator.evaluate(child), generation, parent_idx)
                )
        frontier = sorted([*frontier, *children], key=lambda r: r.score, reverse=True)[:keep]
    return frontier


@dataclass(frozen=True)
class EloItem:
    item_id: str
    rating: float = 1000.0
    comparisons: int = 0


def elo_update(
    a: EloItem, b: EloItem, outcome_a: float, k: float = 24.0
) -> tuple[EloItem, EloItem]:
    if not 0.0 <= outcome_a <= 1.0:
        raise ValueError("outcome_a must be 0, 0.5, or 1-like within [0,1]")
    expected_a = 1.0 / (1.0 + 10 ** ((b.rating - a.rating) / 400.0))
    delta = k * (outcome_a - expected_a)
    return (
        replace(a, rating=a.rating + delta, comparisons=a.comparisons + 1),
        replace(b, rating=b.rating - delta, comparisons=b.comparisons + 1),
    )
