from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentCandidate:
    id: str
    expected_information_gain: float
    cost: float
    feasibility: float
    falsification_power: float
    novelty_resolution: float = 0.0
    risk: float = 0.0

    def __post_init__(self) -> None:
        if self.cost <= 0:
            raise ValueError("cost must be >0")
        for x in (self.feasibility, self.falsification_power, self.novelty_resolution, self.risk):
            if not 0 <= x <= 1:
                raise ValueError("bounded experiment fields must be in [0,1]")

    @property
    def scientific_utility(self) -> float:
        gain = max(0.0, self.expected_information_gain)
        return (
            gain
            * (0.45 + 0.35 * self.falsification_power + 0.20 * self.novelty_resolution)
            * self.feasibility
            / self.cost
            * (1 - 0.5 * self.risk)
        )


@dataclass(frozen=True)
class PortfolioDecision:
    selected: tuple[ExperimentCandidate, ...]
    total_cost: float
    expected_utility: float
    rejected: tuple[str, ...]


def select_portfolio(
    candidates: list[ExperimentCandidate], budget: float, *, max_experiments: int | None = None
) -> PortfolioDecision:
    """Budgeted scientific experiment selection by utility/cost with Pareto pruning.

    This is intentionally transparent rather than an opaque LLM rank. Candidate utilities should be
    sensitivity-tested because information-gain estimates are themselves uncertain.
    """
    if budget <= 0:
        raise ValueError("budget must be positive")
    pareto: list[ExperimentCandidate] = []
    for c in candidates:
        dominated = any(
            (
                o.cost <= c.cost
                and o.expected_information_gain >= c.expected_information_gain
                and o.falsification_power >= c.falsification_power
                and o.feasibility >= c.feasibility
            )
            and (
                o.cost < c.cost
                or o.expected_information_gain > c.expected_information_gain
                or o.falsification_power > c.falsification_power
                or o.feasibility > c.feasibility
            )
            for o in candidates
            if o.id != c.id
        )
        if not dominated:
            pareto.append(c)
    ordered = sorted(
        pareto, key=lambda x: (x.scientific_utility, x.falsification_power), reverse=True
    )
    chosen: list[ExperimentCandidate] = []
    spent = 0.0
    for c in ordered:
        if max_experiments is not None and len(chosen) >= max_experiments:
            break
        if spent + c.cost <= budget + 1e-12:
            chosen.append(c)
            spent += c.cost
    return PortfolioDecision(
        tuple(chosen),
        spent,
        sum(x.scientific_utility for x in chosen),
        tuple(c.id for c in candidates if c not in chosen),
    )


def should_stop_discovery(
    *,
    best_information_gain: float,
    repeated_null_rounds: int,
    budget_remaining_fraction: float,
    min_information_gain: float = 0.02,
    max_null_rounds: int = 3,
) -> bool:
    if not 0 <= budget_remaining_fraction <= 1:
        raise ValueError("budget_remaining_fraction must be [0,1]")
    return (
        best_information_gain < min_information_gain
        or repeated_null_rounds >= max_null_rounds
        or math.isclose(budget_remaining_fraction, 0.0)
    )
