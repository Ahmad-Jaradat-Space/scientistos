from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import mean


class MultiplicityControl(StrEnum):
    NONE = "none"
    BONFERRONI = "bonferroni"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"
    HOLDOUT_CONFIRMATION = "holdout_confirmation"


@dataclass(frozen=True)
class StatisticalTestSpec:
    name: str
    outcome: str
    predictors: tuple[str, ...]
    estimand: str
    null_hypothesis: str
    alpha: float = 0.05
    sidedness: str = "two-sided"
    assumptions: tuple[str, ...] = ()
    robustness_checks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0,1)")
        if self.sidedness not in {"two-sided", "greater", "less"}:
            raise ValueError("invalid sidedness")


@dataclass(frozen=True)
class AnalysisPlan:
    title: str
    primary_tests: tuple[StatisticalTestSpec, ...]
    secondary_tests: tuple[StatisticalTestSpec, ...] = ()
    multiplicity: MultiplicityControl = MultiplicityControl.NONE
    missing_data_strategy: str = "declare"
    exclusion_rules: tuple[str, ...] = ()
    sensitivity_analyses: tuple[str, ...] = ()
    stopping_rule: str = "fixed dataset"
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def preregistration_hash(self) -> str:
        payload = json.dumps(
            self,
            default=lambda x: x.value if isinstance(x, StrEnum) else x.__dict__,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


def validate_analysis_plan(plan: AnalysisPlan) -> tuple[str, ...]:
    issues: list[str] = []
    if not plan.primary_tests:
        issues.append("no primary statistical test is declared")
    family_size = len(plan.primary_tests) + len(plan.secondary_tests)
    if family_size > 1 and plan.multiplicity == MultiplicityControl.NONE:
        issues.append(
            "multiple inferential tests are declared without multiplicity control or holdout confirmation"
        )
    if plan.missing_data_strategy.strip().lower() in {"", "declare"}:
        issues.append("missing-data strategy is not operationally specified")
    if not plan.sensitivity_analyses:
        issues.append("no sensitivity analysis is declared")
    for test in (*plan.primary_tests, *plan.secondary_tests):
        if not test.estimand.strip():
            issues.append(f"{test.name}: estimand is empty")
        if not test.assumptions:
            issues.append(f"{test.name}: assumptions are not declared")
    return tuple(issues)


def benjamini_hochberg(p_values: Iterable[float], alpha: float = 0.05) -> list[bool]:
    values = list(p_values)
    if not all(0 <= p <= 1 for p in values):
        raise ValueError("p-values must be in [0,1]")
    m = len(values)
    if not m:
        return []
    ranked = sorted(enumerate(values), key=lambda x: x[1])
    cutoff_rank = 0
    for rank, (_, p) in enumerate(ranked, start=1):
        if p <= alpha * rank / m:
            cutoff_rank = rank
    rejected = [False] * m
    if cutoff_rank:
        threshold = ranked[cutoff_rank - 1][1]
        for i, p in enumerate(values):
            rejected[i] = p <= threshold
    return rejected


def bonferroni_alpha(alpha: float, m: int) -> float:
    if m < 1:
        raise ValueError("m must be >=1")
    return alpha / m


def cohens_d(a: Iterable[float], b: Iterable[float]) -> float:
    aa, bb = list(a), list(b)
    if len(aa) < 2 or len(bb) < 2:
        raise ValueError("Cohen's d requires at least two observations per group")
    va = sum((x - mean(aa)) ** 2 for x in aa) / (len(aa) - 1)
    vb = sum((x - mean(bb)) ** 2 for x in bb) / (len(bb) - 1)
    pooled = math.sqrt(((len(aa) - 1) * va + (len(bb) - 1) * vb) / (len(aa) + len(bb) - 2))
    if pooled == 0:
        return 0.0
    return (mean(aa) - mean(bb)) / pooled


def bootstrap_ci(
    values: Iterable[float],
    statistic: Callable[[list[float]], float] = mean,
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    data = list(values)
    if len(data) < 2:
        raise ValueError("bootstrap requires at least two observations")
    if not 0 < confidence < 1 or n_resamples < 100:
        raise ValueError("invalid bootstrap configuration")
    rng = random.Random(seed)
    stats = []
    n = len(data)
    for _ in range(n_resamples):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        stats.append(float(statistic(sample)))
    stats.sort()
    tail = (1 - confidence) / 2
    lo = stats[max(0, min(n_resamples - 1, int(tail * n_resamples)))]
    hi = stats[max(0, min(n_resamples - 1, int((1 - tail) * n_resamples) - 1))]
    return lo, hi


def hedges_g(a: Iterable[float], b: Iterable[float]) -> float:
    aa, bb = list(a), list(b)
    d = cohens_d(aa, bb)
    df = len(aa) + len(bb) - 2
    if df <= 1:
        raise ValueError("Hedges' g requires total df >1")
    correction = 1 - 3 / (4 * df - 1)
    return d * correction


def mean_difference_ci(
    a: Iterable[float], b: Iterable[float], confidence: float = 0.95
) -> tuple[float, float, float]:
    import scipy.stats as st

    aa, bb = list(a), list(b)
    if len(aa) < 2 or len(bb) < 2:
        raise ValueError("requires at least two observations per group")
    delta = mean(aa) - mean(bb)
    va = sum((x - mean(aa)) ** 2 for x in aa) / (len(aa) - 1)
    vb = sum((x - mean(bb)) ** 2 for x in bb) / (len(bb) - 1)
    se = math.sqrt(va / len(aa) + vb / len(bb))
    num = (va / len(aa) + vb / len(bb)) ** 2
    den = (va / len(aa)) ** 2 / (len(aa) - 1) + (vb / len(bb)) ** 2 / (len(bb) - 1)
    df = num / den if den else len(aa) + len(bb) - 2
    q = float(st.t.ppf(0.5 + confidence / 2, df))
    return delta, delta - q * se, delta + q * se


def inverse_variance_meta_analysis(
    effects: Iterable[float], standard_errors: Iterable[float], *, random_effects: bool = True
) -> dict[str, float]:
    import numpy as np

    eff = np.asarray(list(effects), dtype=float)
    se = np.asarray(list(standard_errors), dtype=float)
    if len(eff) < 2 or len(eff) != len(se) or np.any(se <= 0):
        raise ValueError("meta-analysis requires >=2 effects and positive matching SEs")
    w = 1 / se**2
    fixed = float(np.sum(w * eff) / np.sum(w))
    q = float(np.sum(w * (eff - fixed) ** 2))
    df = len(eff) - 1
    c = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    wr = 1 / (se**2 + tau2) if random_effects else w
    pooled = float(np.sum(wr * eff) / np.sum(wr))
    pooled_se = float(math.sqrt(1 / np.sum(wr)))
    i2 = max(0.0, (q - df) / q) * 100 if q > 0 else 0.0
    return {"effect": pooled, "se": pooled_se, "tau2": tau2, "I2_percent": i2, "Q": q}


def power_two_sample_t(effect_size: float, n_per_group: int, alpha: float = 0.05) -> float:
    if n_per_group < 2 or alpha <= 0 or alpha >= 1:
        raise ValueError("invalid power inputs")
    from statsmodels.stats.power import TTestIndPower

    return float(
        TTestIndPower().power(
            effect_size=abs(effect_size),
            nobs1=n_per_group,
            alpha=alpha,
            ratio=1.0,
            alternative="two-sided",
        )
    )


def required_n_two_sample_t(
    effect_size: float, target_power: float = 0.8, alpha: float = 0.05
) -> int:
    if effect_size == 0 or not 0 < target_power < 1:
        raise ValueError("effect_size must be nonzero and power in (0,1)")
    from statsmodels.stats.power import TTestIndPower

    n = TTestIndPower().solve_power(
        effect_size=abs(effect_size),
        power=target_power,
        alpha=alpha,
        ratio=1.0,
        alternative="two-sided",
    )
    return int(math.ceil(float(n)))
