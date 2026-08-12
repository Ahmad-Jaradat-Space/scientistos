from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.stats as st

from .parity import ExternalBenchmarkRecord


@dataclass(frozen=True)
class RobustSuperiorityResult:
    n_pairs: int
    n_tasks: int
    mean_delta: float
    bootstrap_ci95: tuple[float, float]
    median_delta: float
    wilcoxon_p: float
    win_rate: float
    loss_rate: float
    superior: bool
    noninferior: bool


def robust_paired_superiority(
    treatments: Sequence[ExternalBenchmarkRecord],
    controls: Sequence[ExternalBenchmarkRecord],
    *,
    higher_is_better: bool = True,
    noninferiority_margin: float = 0,
    min_pairs: int = 2,
    min_total_tasks: int = 20,
    bootstrap_samples: int = 5000,
    seed: int = 0,
) -> RobustSuperiorityResult:
    cmap = {r.comparison_fingerprint: r for r in controls if r.comparison_fingerprint}
    deltas = []
    pairs = 0
    for t in treatments:
        c = cmap.get(t.comparison_fingerprint)
        if c is None:
            continue
        if not (
            t.matched_budget
            and c.matched_budget
            and t.raw_artifacts_retained
            and c.raw_artifacts_retained
        ):
            continue
        if len(t.scores) != len(c.scores):
            continue
        d = np.asarray(t.scores, float) - np.asarray(c.scores, float)
        if not higher_is_better:
            d = -d
        deltas.extend(d.tolist())
        pairs += 1
    if pairs < min_pairs or len(deltas) < min_total_tasks:
        raise ValueError("insufficient independent matched runs/tasks for robust superiority")
    d = np.asarray(deltas, float)
    rng = np.random.default_rng(seed)
    boots = np.empty(bootstrap_samples)
    for i in range(bootstrap_samples):
        boots[i] = float(rng.choice(d, size=len(d), replace=True).mean())
    ci = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
    nonzero = d[d != 0]
    p = float(st.wilcoxon(nonzero, alternative="greater").pvalue) if len(nonzero) >= 5 else 1.0
    return RobustSuperiorityResult(
        pairs,
        len(d),
        float(d.mean()),
        ci,
        float(np.median(d)),
        p,
        float(np.mean(d > 0)),
        float(np.mean(d < 0)),
        ci[0] > 0 and p < 0.05,
        ci[0] >= -noninferiority_margin,
    )


def holm_familywise(p_values: Sequence[float]) -> tuple[float, ...]:
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (len(p) - rank) * p[idx])
        running = max(running, adj)
        out[idx] = running
    return tuple(map(float, out))
