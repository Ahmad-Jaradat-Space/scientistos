from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class HypothesisCandidate:
    hypothesis_id: str
    statement: str
    predictions: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    lineage: tuple[str, ...] = ()


@dataclass(frozen=True)
class CriterionScore:
    plausibility: float
    novelty: float
    testability: float
    falsifiability: float
    evidence_grounding: float
    risk: float = 0.0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")

    @property
    def composite(self) -> float:
        # Geometric mean punishes a single catastrophic weakness. Risk is a penalty, not a reward.
        positives = [
            self.plausibility,
            self.novelty,
            self.testability,
            self.falsifiability,
            self.evidence_grounding,
        ]
        geo = math.prod(max(1e-6, x) for x in positives) ** (1 / len(positives))
        return max(0.0, geo * (1.0 - 0.5 * self.risk))


class HypothesisEvaluator(Protocol):
    def score(self, candidate: HypothesisCandidate) -> CriterionScore: ...


class HypothesisMutator(Protocol):
    def mutate(self, candidate: HypothesisCandidate, n: int) -> list[HypothesisCandidate]: ...


@dataclass(frozen=True)
class TournamentEntry:
    candidate: HypothesisCandidate
    score: CriterionScore
    rank: int


@dataclass(frozen=True)
class DiscoveryRound:
    round_index: int
    entries: tuple[TournamentEntry, ...]
    evaluator_name: str
    notes: tuple[str, ...] = ()


def rank_hypotheses(
    candidates: list[HypothesisCandidate],
    evaluator: HypothesisEvaluator,
    *,
    evaluator_name: str = "objective-or-independent-evaluator",
    round_index: int = 0,
) -> DiscoveryRound:
    scored = [(c, evaluator.score(c)) for c in candidates]
    ordered = sorted(scored, key=lambda x: x[1].composite, reverse=True)
    entries = tuple(
        TournamentEntry(candidate=c, score=s, rank=i + 1) for i, (c, s) in enumerate(ordered)
    )
    return DiscoveryRound(round_index=round_index, entries=entries, evaluator_name=evaluator_name)


def evolve_discovery(
    seeds: list[HypothesisCandidate],
    evaluator: HypothesisEvaluator,
    mutator: HypothesisMutator,
    *,
    rounds: int = 3,
    survivors: int = 4,
    children_per_survivor: int = 3,
) -> list[DiscoveryRound]:
    if not seeds:
        return []
    population = list(seeds)
    history: list[DiscoveryRound] = []
    for r in range(rounds + 1):
        current = rank_hypotheses(population, evaluator, round_index=r)
        history.append(current)
        if r == rounds:
            break
        parents = [e.candidate for e in current.entries[:survivors]]
        children: list[HypothesisCandidate] = []
        for parent in parents:
            children.extend(mutator.mutate(parent, children_per_survivor))
        # Retain elites to prevent mutation-only regression, a simple elitist evolutionary strategy.
        by_id = {c.hypothesis_id: c for c in [*parents, *children]}
        population = list(by_id.values())
    return history
