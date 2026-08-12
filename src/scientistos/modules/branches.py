from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum


class BranchStatus(StrEnum):
    OPEN = "open"
    PAUSED = "paused"
    REJECTED = "rejected"
    COMPLETE = "complete"


@dataclass(frozen=True)
class ResearchBranch:
    branch_id: str
    objective: str
    expected_information_gain: float
    expected_cost: float
    evidence_deficit: float
    novelty_potential: float
    attempts: int = 0
    status: BranchStatus = BranchStatus.OPEN

    def __post_init__(self) -> None:
        for name in ("expected_information_gain", "evidence_deficit", "novelty_potential"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        if self.expected_cost < 0:
            raise ValueError("expected_cost must be non-negative")


def branch_priority(
    branch: ResearchBranch, *, total_attempts: int, exploration: float = 0.15
) -> float:
    if branch.status != BranchStatus.OPEN:
        return float("-inf")
    benefit = (
        0.45 * branch.expected_information_gain
        + 0.35 * branch.evidence_deficit
        + 0.20 * branch.novelty_potential
    )
    cost = max(0.05, branch.expected_cost)
    explore = exploration * math.sqrt(math.log(total_attempts + 2) / (branch.attempts + 1))
    return benefit / cost + explore


def choose_branch(branches: list[ResearchBranch], *, total_attempts: int = 0) -> ResearchBranch:
    eligible = [b for b in branches if b.status == BranchStatus.OPEN]
    if not eligible:
        raise LookupError("no open research branch")
    return max(eligible, key=lambda b: branch_priority(b, total_attempts=total_attempts))
