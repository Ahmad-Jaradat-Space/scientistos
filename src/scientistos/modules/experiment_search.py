from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Generic, Protocol, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ObjectiveScore:
    primary: float
    validity: float = 1.0
    cost: float = 0.0
    secondary: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.primary):
            raise ValueError("primary score must be finite")
        if not 0.0 <= self.validity <= 1.0:
            raise ValueError("validity must be in [0,1]")
        if self.cost < 0 or not math.isfinite(self.cost):
            raise ValueError("cost must be finite and non-negative")

    def utility(self, *, cost_weight: float = 0.0) -> float:
        return self.primary * self.validity - cost_weight * self.cost


class CandidateMutator(Protocol[T]):
    def mutate(self, candidate: T) -> T: ...


class CandidateEvaluator(Protocol[T]):
    def evaluate(self, candidate: T) -> ObjectiveScore: ...


@dataclass
class SearchNode(Generic[T]):
    candidate: T
    score: ObjectiveScore
    parent: int | None
    visits: int = 1
    depth: int = 0


@dataclass(frozen=True)
class TreeSearchResult(Generic[T]):
    best_candidate: T
    best_score: ObjectiveScore
    nodes: tuple[SearchNode[T], ...]
    iterations: int


def ucb_tree_search(
    root: T,
    mutator: CandidateMutator[T],
    evaluator: CandidateEvaluator[T],
    *,
    iterations: int = 20,
    exploration: float = 1.2,
    cost_weight: float = 0.0,
) -> TreeSearchResult[T]:
    """Objective-first tree search for scorable computational research tasks.

    The scientific contract is intentionally narrow: this function optimizes a declared executable
    objective. A better score is not automatically a better scientific explanation, causal theory,
    or publication claim. Those require the evidence/falsification layers.
    """
    if iterations < 0 or exploration < 0 or cost_weight < 0:
        raise ValueError("invalid search configuration")
    nodes: list[SearchNode[T]] = [SearchNode(root, evaluator.evaluate(root), None, depth=0)]
    for _ in range(iterations):
        total_visits = sum(n.visits for n in nodes)
        utilities = [n.score.utility(cost_weight=cost_weight) for n in nodes]
        min_u, max_u = min(utilities), max(utilities)
        span = max(1e-12, max_u - min_u)

        def acquisition(i: int) -> float:
            node = nodes[i]
            normalized = (utilities[i] - min_u) / span if span > 1e-12 else 0.5
            bonus = exploration * math.sqrt(math.log(total_visits + 1) / node.visits)
            return normalized + bonus

        parent_idx = max(range(len(nodes)), key=acquisition)
        parent = nodes[parent_idx]
        child = mutator.mutate(parent.candidate)
        child_score = evaluator.evaluate(child)
        nodes.append(SearchNode(child, child_score, parent_idx, depth=parent.depth + 1))
        # Visit counts are path statistics used only for exploration scheduling.
        cursor: int | None = parent_idx
        while cursor is not None:
            nodes[cursor].visits += 1
            cursor = nodes[cursor].parent

    best_idx = max(range(len(nodes)), key=lambda i: nodes[i].score.utility(cost_weight=cost_weight))
    return TreeSearchResult(
        nodes[best_idx].candidate, nodes[best_idx].score, tuple(nodes), iterations
    )
