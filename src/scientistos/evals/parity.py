from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class ParityGate:
    capability: str
    benchmark: str
    metric: str
    direction: str  # higher/lower
    baseline: float
    margin: float = 0.0
    min_replicates: int = 3

    def passes(self, scores: Sequence[float]) -> bool:
        if len(scores) < self.min_replicates:
            return False
        value = mean(scores)
        return (
            value >= self.baseline + self.margin
            if self.direction == "higher"
            else value <= self.baseline - self.margin
        )


# Published/public thresholds are reference targets, not ScientistOS measurements.
PUBLISHED_REFERENCE_GATES: tuple[ParityGate, ...] = (
    ParityGate("causal_inference", "causalgame", "survival", "higher", 68.0, 0.1, 3),
    ParityGate("multimodal_rag", "chart_mrag", "correctness", "higher", 71.15, 0.1, 3),
)


@dataclass(frozen=True)
class ExternalBenchmarkRecord:
    capability: str
    benchmark: str
    model: str
    scaffold: str
    scores: tuple[float, ...]
    matched_budget: bool
    raw_artifacts_retained: bool
    blind_adjudication: bool
    comparison_fingerprint: str | None = None


def capability_green(record: ExternalBenchmarkRecord, gate: ParityGate) -> bool:
    return (
        record.capability == gate.capability
        and record.benchmark == gate.benchmark
        and record.matched_budget
        and record.raw_artifacts_retained
        and gate.passes(record.scores)
        and (record.blind_adjudication or record.benchmark in {"causalgame", "chart_mrag"})
    )


def load_external_record(path: str | Path) -> ExternalBenchmarkRecord:
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    return ExternalBenchmarkRecord(
        p["capability"],
        p["benchmark"],
        p["model"],
        p["scaffold"],
        tuple(float(x) for x in p["scores"]),
        bool(p["matched_budget"]),
        bool(p["raw_artifacts_retained"]),
        bool(p.get("blind_adjudication", False)),
        p.get("comparison_fingerprint"),
    )


def status_matrix(
    records: Sequence[ExternalBenchmarkRecord], gates: Sequence[ParityGate]
) -> Mapping[str, bool]:
    out = {g.capability: False for g in gates}
    for g in gates:
        out[g.capability] = any(capability_green(r, g) for r in records)
    return out


@dataclass(frozen=True)
class PairedParityResult:
    capability: str
    benchmark: str
    n: int
    treatment_mean: float
    control_mean: float
    mean_delta: float
    ci95: tuple[float, float]
    noninferior: bool
    superior: bool


def paired_parity(
    treatment: ExternalBenchmarkRecord,
    control: ExternalBenchmarkRecord,
    *,
    noninferiority_margin: float = 0.0,
    higher_is_better: bool = True,
) -> PairedParityResult:
    import math

    import scipy.stats as st

    if treatment.capability != control.capability or treatment.benchmark != control.benchmark:
        raise ValueError("records must target same capability/benchmark")
    if (
        treatment.comparison_fingerprint
        and control.comparison_fingerprint
        and treatment.comparison_fingerprint != control.comparison_fingerprint
    ):
        raise ValueError("comparison fingerprints differ")
    if len(treatment.scores) != len(control.scores) or len(treatment.scores) < 3:
        raise ValueError("paired comparison requires >=3 aligned scores")
    if not (
        treatment.matched_budget
        and control.matched_budget
        and treatment.raw_artifacts_retained
        and control.raw_artifacts_retained
    ):
        raise ValueError("matched-budget raw-artifact records required")
    d = [
        (a - b) if higher_is_better else (b - a)
        for a, b in zip(treatment.scores, control.scores, strict=True)
    ]
    n = len(d)
    m = sum(d) / n
    if n > 1:
        import statistics

        se = statistics.stdev(d) / math.sqrt(n)
        q = float(st.t.ppf(0.975, n - 1))
        ci = (m - q * se, m + q * se)
    else:
        ci = (m, m)
    tmean = sum(treatment.scores) / n
    cmean = sum(control.scores) / n
    return PairedParityResult(
        treatment.capability,
        treatment.benchmark,
        n,
        tmean,
        cmean,
        m,
        ci,
        ci[0] >= -noninferiority_margin,
        ci[0] > 0,
    )
