from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, pstdev


def _canonical(data: object) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class BenchmarkRunConfig:
    benchmark: str
    model: str
    scaffold_commit: str
    replicate: int
    task_subset: str = "all"
    seed: int | None = None
    budget_usd: float | None = None
    timeout_seconds: float | None = None
    tool_profile: str = "default"
    notes: str = ""

    @property
    def run_id(self) -> str:
        body = _canonical(self.__dict__)
        return hashlib.sha256(body.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class BenchmarkMeasurement:
    run_id: str
    benchmark: str
    primary_metric: str
    score: float
    model: str
    scaffold_commit: str
    replicate: int
    cost_usd: float | None = None
    wall_seconds: float | None = None
    task_count: int | None = None
    failures: int = 0
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True)
class AggregateMeasurement:
    benchmark: str
    primary_metric: str
    n: int
    mean: float
    std: float
    min: float
    max: float


def aggregate_measurements(rows: list[BenchmarkMeasurement]) -> AggregateMeasurement:
    if not rows:
        raise ValueError("no measurements")
    b = {r.benchmark for r in rows}
    m = {r.primary_metric for r in rows}
    if len(b) != 1 or len(m) != 1:
        raise ValueError("measurements must share benchmark and metric")
    scores = [r.score for r in rows]
    return AggregateMeasurement(
        benchmark=rows[0].benchmark,
        primary_metric=rows[0].primary_metric,
        n=len(rows),
        mean=mean(scores),
        std=pstdev(scores) if len(scores) > 1 else 0.0,
        min=min(scores),
        max=max(scores),
    )


def append_measurement(path: str | Path, row: BenchmarkMeasurement) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(_canonical(row.__dict__) + "\n")
