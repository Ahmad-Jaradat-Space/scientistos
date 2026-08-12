from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Generic, TypeVar

T = TypeVar("T")


class TrialState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PRUNED = "pruned"


@dataclass
class Trial(Generic[T]):
    trial_id: str
    candidate: T
    fidelity: float
    score: float | None = None
    validity: float = 1.0
    cost: float = 0.0
    state: TrialState = TrialState.PENDING
    attempts: int = 0
    error: str | None = None


@dataclass(frozen=True)
class SchedulerSummary:
    trials: int
    succeeded: int
    failed: int
    pruned: int
    spent: float
    best_trial_id: str | None


Evaluator = Callable[[T, float], Awaitable[tuple[float, float, float]]]


class AsyncHyperbandScheduler(Generic[T]):
    """Fault-tolerant successive-halving scheduler for expensive scientific experiments.

    Evaluator returns (objective_score, validity, cost). Invalid trials cannot win merely by score.
    """

    def __init__(
        self,
        evaluator: Evaluator[T],
        *,
        fidelities: tuple[float, ...] = (0.25, 0.5, 1.0),
        eta: int = 3,
        max_concurrency: int = 4,
        min_validity: float = 0.8,
        max_retries: int = 1,
        budget: float = math.inf,
    ):
        if not fidelities or any(x <= 0 for x in fidelities):
            raise ValueError("positive fidelities required")
        if eta < 2:
            raise ValueError("eta must be >=2")
        self.evaluator = evaluator
        self.fidelities = tuple(sorted(fidelities))
        self.eta = eta
        self.max_concurrency = max_concurrency
        self.min_validity = min_validity
        self.max_retries = max_retries
        self.budget = budget
        self.spent = 0.0

    async def run(self, candidates: list[T]) -> tuple[tuple[Trial[T], ...], SchedulerSummary]:
        active = [Trial(f"t{i}", c, self.fidelities[0]) for i, c in enumerate(candidates)]
        all_trials: list[Trial[T]] = []
        for fi, fid in enumerate(self.fidelities):
            for t in active:
                t.fidelity = fid
            await self._evaluate_round(active)
            all_trials.extend(active)
            good = [
                t
                for t in active
                if t.state == TrialState.SUCCEEDED and t.validity >= self.min_validity
            ]
            good.sort(key=lambda t: (float(t.score or -math.inf), -t.cost), reverse=True)
            if fi == len(self.fidelities) - 1 or not good:
                break
            keep = max(1, math.ceil(len(good) / self.eta))
            survivors = good[:keep]
            for t in good[keep:]:
                t.state = TrialState.PRUNED
            active = [Trial(t.trial_id, t.candidate, self.fidelities[fi + 1]) for t in survivors]
        succeeded = [
            t
            for t in all_trials
            if t.state == TrialState.SUCCEEDED and t.validity >= self.min_validity
        ]
        best = max(succeeded, key=lambda t: float(t.score or -math.inf), default=None)
        summary = SchedulerSummary(
            len(all_trials),
            sum(t.state == TrialState.SUCCEEDED for t in all_trials),
            sum(t.state == TrialState.FAILED for t in all_trials),
            sum(t.state == TrialState.PRUNED for t in all_trials),
            self.spent,
            best.trial_id if best else None,
        )
        return tuple(all_trials), summary

    async def _evaluate_round(self, trials: list[Trial[T]]) -> None:
        sem = asyncio.Semaphore(self.max_concurrency)
        lock = asyncio.Lock()

        async def one(t: Trial[T]):
            nonlocal sem
            async with sem:
                if self.spent >= self.budget:
                    t.state = TrialState.PRUNED
                    t.error = "budget exhausted"
                    return
                t.state = TrialState.RUNNING
                for attempt in range(self.max_retries + 1):
                    t.attempts += 1
                    try:
                        score, validity, cost = await self.evaluator(t.candidate, t.fidelity)
                        async with lock:
                            if self.spent + cost > self.budget:
                                t.state = TrialState.PRUNED
                                t.error = "trial would exceed budget"
                                return
                            self.spent += cost
                        t.score = float(score)
                        t.validity = float(validity)
                        t.cost = float(cost)
                        t.state = TrialState.SUCCEEDED
                        return
                    except Exception as e:
                        t.error = f"{type(e).__name__}: {e}"
                        if attempt >= self.max_retries:
                            t.state = TrialState.FAILED

        await asyncio.gather(*(one(t) for t in trials))


def save_scheduler_trace(
    path: str | Path, trials: tuple[Trial, ...], summary: SchedulerSummary
) -> None:
    payload = {
        "summary": summary.__dict__,
        "trials": [
            {
                "trial_id": t.trial_id,
                "candidate": repr(t.candidate),
                "fidelity": t.fidelity,
                "score": t.score,
                "validity": t.validity,
                "cost": t.cost,
                "state": t.state.value,
                "attempts": t.attempts,
                "error": t.error,
            }
            for t in trials
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
