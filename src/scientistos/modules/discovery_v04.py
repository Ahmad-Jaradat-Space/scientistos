from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Generic, TypeVar

from .experiment_search import ObjectiveScore

T = TypeVar("T")


@dataclass(frozen=True)
class KnowledgeItem:
    id: str
    status: str  # known/uncertain/contradicted/falsified/untested/promising/failed
    statement: str
    confidence: float
    evidence_ids: tuple[str, ...] = ()
    cycle: int = 0


@dataclass
class WorldModel:
    items: dict[str, KnowledgeItem] = field(default_factory=dict)
    failed_experiments: dict[str, str] = field(default_factory=dict)
    completed_experiments: dict[str, ObjectiveScore] = field(default_factory=dict)

    def update(self, item: KnowledgeItem) -> None:
        if item.status not in {
            "known",
            "uncertain",
            "contradicted",
            "falsified",
            "untested",
            "promising",
            "failed",
        }:
            raise ValueError("invalid knowledge status")
        self.items[item.id] = item

    def remember_failure(self, experiment_id: str, reason: str) -> None:
        self.failed_experiments[experiment_id] = reason

    def to_json(self) -> str:
        return json.dumps(
            {
                "items": {k: asdict(v) for k, v in self.items.items()},
                "failed_experiments": self.failed_experiments,
                "completed_experiments": {
                    k: asdict(v) for k, v in self.completed_experiments.items()
                },
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, value: str) -> WorldModel:
        p = json.loads(value)
        w = cls()
        w.items = {k: KnowledgeItem(**v) for k, v in p.get("items", {}).items()}
        w.failed_experiments = dict(p.get("failed_experiments", {}))
        w.completed_experiments = {
            k: ObjectiveScore(**v) for k, v in p.get("completed_experiments", {}).items()
        }
        return w


@dataclass(frozen=True)
class SearchTask(Generic[T]):
    id: str
    candidate: T
    expected_information_gain: float
    falsification_power: float
    cost: float
    risk: float = 0.0

    @property
    def scientific_value(self) -> float:
        return (self.expected_information_gain + self.falsification_power) / (
            1 + self.cost + 2 * self.risk
        )


@dataclass(frozen=True)
class ParallelSearchResult(Generic[T]):
    completed: tuple[tuple[SearchTask[T], ObjectiveScore], ...]
    failed: tuple[tuple[str, str], ...]
    spent: float


async def parallel_experiment_search(
    tasks: list[SearchTask[T]],
    evaluator: Callable[[T], Awaitable[ObjectiveScore]],
    *,
    budget: float,
    workers: int = 4,
    min_validity: float = 0.8,
) -> ParallelSearchResult[T]:
    """Budget-aware asynchronous scientific experiment scheduler with failure memory."""
    if workers < 1 or budget < 0:
        raise ValueError("invalid scheduler config")
    ordered = sorted(tasks, key=lambda t: t.scientific_value, reverse=True)
    chosen = []
    spent = 0.0
    for t in ordered:
        if spent + t.cost <= budget:
            chosen.append(t)
            spent += t.cost
    sem = asyncio.Semaphore(workers)

    async def run(t: SearchTask[T]):
        async with sem:
            try:
                s = await evaluator(t.candidate)
                if s.validity < min_validity:
                    return None, (t.id, f"validity below threshold: {s.validity:.3f}")
                return (t, s), None
            except Exception as exc:
                return None, (t.id, f"{type(exc).__name__}: {exc}")

    rows = await asyncio.gather(*(run(t) for t in chosen))
    return ParallelSearchResult(
        tuple(x for x, _ in rows if x is not None),
        tuple(e for _, e in rows if e is not None),
        spent,
    )


def save_checkpoint(world: WorldModel, path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = world.to_json()
    p.write_text(text, encoding="utf-8")
    return text


def load_checkpoint(path: str | Path) -> WorldModel:
    return WorldModel.from_json(Path(path).read_text(encoding="utf-8"))
