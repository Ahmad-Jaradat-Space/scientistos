from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from ..modules.reproducibility import sha256_text
from ..sandbox.base import Sandbox
from .contracts import BenchmarkMeasurement, BenchmarkRunConfig


@dataclass(frozen=True)
class BenchmarkExecution:
    measurement: BenchmarkMeasurement
    stdout_digest: str
    stderr_digest: str
    exit_code: int
    raw_score_payload: dict[str, object]


class SandboxBenchmarkRunner:
    """Run a benchmark command in an explicit sandbox and capture a reproducible measurement.

    Contract: the benchmark command must emit one JSON object on its final non-empty stdout line with
    numeric key `score`; optional `metric`, `task_count`, `cost_usd`, and `metadata` are accepted.
    """

    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox

    def run(
        self,
        config: BenchmarkRunConfig,
        command: list[str],
        workspace: str | Path,
        *,
        timeout_seconds: int = 3600,
    ) -> BenchmarkExecution:
        start = time.perf_counter()
        result = self.sandbox.run(command, Path(workspace), timeout_seconds=timeout_seconds)
        elapsed = time.perf_counter() - start
        if result.exit_code != 0:
            raise RuntimeError(
                f"benchmark command failed with exit code {result.exit_code}: {result.stderr[-500:]}"
            )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            raise ValueError("benchmark emitted no stdout score payload")
        try:
            payload = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise ValueError("benchmark final stdout line must be JSON") from exc
        if not isinstance(payload, dict) or "score" not in payload:
            raise ValueError("benchmark score payload must be an object containing `score`")
        score = float(payload["score"])
        measurement = BenchmarkMeasurement(
            run_id=config.run_id,
            benchmark=config.benchmark,
            primary_metric=str(payload.get("metric") or "score"),
            score=score,
            model=config.model,
            scaffold_commit=config.scaffold_commit,
            replicate=config.replicate,
            cost_usd=(float(payload["cost_usd"]) if payload.get("cost_usd") is not None else None),
            wall_seconds=elapsed,
            task_count=(
                int(payload["task_count"]) if payload.get("task_count") is not None else None
            ),
            metadata=dict(payload.get("metadata") or {}),
        )
        return BenchmarkExecution(
            measurement=measurement,
            stdout_digest=sha256_text(result.stdout),
            stderr_digest=sha256_text(result.stderr),
            exit_code=result.exit_code,
            raw_score_payload=payload,
        )


@dataclass(frozen=True)
class PairedScaffoldComparison:
    benchmark: str
    metric: str
    n_pairs: int
    mean_delta: float
    win_rate: float
    deltas: tuple[float, ...]


def compare_paired_scaffolds(
    treatment: list[BenchmarkMeasurement],
    control: list[BenchmarkMeasurement],
) -> PairedScaffoldComparison:
    def key(row: BenchmarkMeasurement) -> tuple[int, str]:
        return row.replicate, str(row.metadata.get("task_subset", "all"))

    t = {key(x): x for x in treatment}
    c = {key(x): x for x in control}
    common = sorted(t.keys() & c.keys())
    if not common:
        raise ValueError("no paired measurements")
    deltas = tuple(t[k].score - c[k].score for k in common)
    return PairedScaffoldComparison(
        benchmark=t[common[0]].benchmark,
        metric=t[common[0]].primary_metric,
        n_pairs=len(deltas),
        mean_delta=mean(deltas),
        win_rate=sum(d > 0 for d in deltas) / len(deltas),
        deltas=deltas,
    )
