from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm

from .causal import CausalEstimate
from .causal_v04 import CausalGraph, propensity_scores


@dataclass(frozen=True)
class CausalIdentificationReport:
    treatment: str
    outcome: str
    acyclic: bool
    minimal_adjustment_sets: tuple[tuple[str, ...], ...]
    forbidden_adjustment_nodes: tuple[str, ...]
    frontdoor_mediators: tuple[str, ...]
    identifiable_by_observed_backdoor: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class CausalStressTest:
    name: str
    passed: bool
    value: float | None
    threshold: float | None
    interpretation: str


def graph_is_acyclic(graph: CausalGraph) -> bool:
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str) -> bool:
        if node in visiting:
            return False
        if node in visited:
            return True
        visiting.add(node)
        for child in graph.children(node):
            if not dfs(child):
                return False
        visiting.remove(node)
        visited.add(node)
        return True

    return all(dfs(n) for n in graph.nodes)


def identify_causal_effect(
    graph: CausalGraph, treatment: str, outcome: str, *, max_adjustment_size: int = 6
) -> CausalIdentificationReport:
    acyclic = graph_is_acyclic(graph)
    warnings: list[str] = []
    if not acyclic:
        warnings.append("graph contains a directed cycle; DAG identification rules do not apply")
        return CausalIdentificationReport(
            treatment, outcome, False, (), (), (), False, tuple(warnings)
        )
    descendants = tuple(sorted(graph.descendants(treatment)))
    forbidden = tuple(x for x in descendants if x != outcome)
    adjustment = graph.backdoor_adjustment_sets(treatment, outcome, max_size=max_adjustment_size)
    frontdoor = tuple(
        sorted(
            m
            for m in graph.nodes - {treatment, outcome}
            if graph.satisfies_frontdoor(treatment, m, outcome)
        )
    )
    if not adjustment and not frontdoor:
        warnings.append(
            "no observed backdoor/front-door identification found; do not estimate a causal effect from this graph without additional assumptions"
        )
    if adjustment == ((),):
        warnings.append("empty adjustment set is sufficient according to the declared graph")
    return CausalIdentificationReport(
        treatment,
        outcome,
        True,
        adjustment,
        forbidden,
        frontdoor,
        bool(adjustment),
        tuple(warnings),
    )


def g_computation_ate(
    outcome: Iterable[float], treatment: Iterable[int], covariates: Sequence[Sequence[float]]
) -> CausalEstimate:
    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), float)
    x = np.asarray(covariates, float)
    if x.ndim == 1:
        x = x[:, None]
    if len(y) != len(t) or len(y) != x.shape[0]:
        raise ValueError("aligned arrays required")
    X = sm.add_constant(np.column_stack([t, x]), has_constant="add")
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    X1 = sm.add_constant(np.column_stack([np.ones(len(y)), x]), has_constant="add")
    X0 = sm.add_constant(np.column_stack([np.zeros(len(y)), x]), has_constant="add")
    diff = np.asarray(fit.predict(X1) - fit.predict(X0), float)
    # Parametric bootstrap proxy based on coefficient covariance for uncertainty of the treatment coefficient.
    se = float(fit.bse[1])
    return CausalEstimate(
        "parametric g-computation ATE",
        float(diff.mean()),
        se,
        ("consistency", "conditional exchangeability", "positivity", "correct outcome model"),
        {"r_squared": float(fit.rsquared), "n": float(len(y))},
    )


def overlap_weighted_ate(
    outcome: Iterable[float], treatment: Iterable[int], covariates: Sequence[Sequence[float]]
) -> CausalEstimate:
    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), float)
    p = propensity_scores(t, covariates)
    w = np.where(t == 1, 1 - p, p)
    wt = t * w
    wc = (1 - t) * w
    mu1 = float(np.sum(wt * y) / np.sum(wt))
    mu0 = float(np.sum(wc * y) / np.sum(wc))
    est = mu1 - mu0
    # Hájek-style weighted residual influence approximation.
    inf = wt / np.mean(wt) * (y - mu1) - wc / np.mean(wc) * (y - mu0)
    se = float(np.std(inf, ddof=1) / np.sqrt(len(y)))
    ess = float((w.sum() ** 2) / np.sum(w * w))
    return CausalEstimate(
        "overlap-weighted ATE in overlap population",
        est,
        se,
        ("consistency", "conditional exchangeability", "propensity model adequate"),
        {"effective_n": ess, "min_propensity": float(p.min()), "max_propensity": float(p.max())},
    )


def placebo_treatment_test(
    outcome: Iterable[float],
    placebo_treatment: Iterable[int],
    covariates: Sequence[Sequence[float]],
) -> CausalEstimate:
    return g_computation_ate(outcome, placebo_treatment, covariates)


def positivity_stress_test(
    treatment: Iterable[int],
    covariates: Sequence[Sequence[float]],
    *,
    lower: float = 0.05,
    upper: float = 0.95,
) -> CausalStressTest:
    p = propensity_scores(treatment, covariates)
    frac = float(np.mean((p < lower) | (p > upper)))
    return CausalStressTest(
        "positivity_overlap",
        frac == 0.0,
        frac,
        0.0,
        f"{frac:.1%} of observations have propensity outside [{lower:.2f},{upper:.2f}]",
    )


def balance_stress_test(
    treatment: Iterable[int], covariates: Sequence[Sequence[float]], *, threshold: float = 0.1
) -> CausalStressTest:
    t = np.asarray(list(treatment), int)
    x = np.asarray(covariates, float)
    if x.ndim == 1:
        x = x[:, None]
    smds = []
    for j in range(x.shape[1]):
        a = x[t == 1, j]
        b = x[t == 0, j]
        va = np.var(a, ddof=1)
        vb = np.var(b, ddof=1)
        denom = np.sqrt((va + vb) / 2)
        smds.append(float((np.mean(a) - np.mean(b)) / denom) if denom else 0.0)
    mx = max(map(abs, smds), default=0.0)
    return CausalStressTest(
        "raw_covariate_balance",
        mx <= threshold,
        mx,
        threshold,
        "maximum absolute standardized mean difference before adjustment",
    )


def subgroup_dr_effects(
    outcome: Iterable[float],
    treatment: Iterable[int],
    covariates: Sequence[Sequence[float]],
    subgroup: Iterable[object],
) -> dict[str, CausalEstimate]:
    """Doubly robust subgroup effects using a shared nuisance model and AIPW pseudo-outcome."""
    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), float)
    x = np.asarray(covariates, float)
    g = np.asarray(list(subgroup), object)
    if x.ndim == 1:
        x = x[:, None]
    if not (len(y) == len(t) == len(g) == x.shape[0]):
        raise ValueError("aligned arrays required")
    ps = propensity_scores(t, x)
    m1 = np.asarray(
        sm.OLS(y[t == 1], sm.add_constant(x[t == 1], has_constant="add"))
        .fit()
        .predict(sm.add_constant(x, has_constant="add")),
        float,
    )
    m0 = np.asarray(
        sm.OLS(y[t == 0], sm.add_constant(x[t == 0], has_constant="add"))
        .fit()
        .predict(sm.add_constant(x, has_constant="add")),
        float,
    )
    psi = (m1 - m0) + t * (y - m1) / ps - (1 - t) * (y - m0) / (1 - ps)
    out = {}
    for value in np.unique(g):
        arr = psi[g == value]
        if len(arr) < 3:
            continue
        out[str(value)] = CausalEstimate(
            f"doubly robust subgroup ATE: {value}",
            float(arr.mean()),
            float(arr.std(ddof=1) / np.sqrt(len(arr))),
            ("conditional exchangeability", "positivity", "shared nuisance models"),
            {"n": float(len(arr))},
        )
    return out


def intervention_discrimination_score(
    graphs: Sequence[CausalGraph], intervention: str, observed: str
) -> int:
    """Count pairwise DAG disagreements about whether intervention can causally reach observed.

    This is a structural experiment-design heuristic: interventions that separate more candidate DAGs
    are preferred for causal discovery. It does not model effect magnitude or experiment cost.
    """
    reaches = []
    for g in graphs:
        reaches.append(observed in g.descendants(intervention))
    return sum(a != b for a, b in itertools.combinations(reaches, 2))


def rank_discriminating_interventions(
    graphs: Sequence[CausalGraph], candidate_interventions: Iterable[str], observed: str
) -> tuple[tuple[str, int], ...]:
    rows = [
        (x, intervention_discrimination_score(graphs, x, observed)) for x in candidate_interventions
    ]
    return tuple(sorted(rows, key=lambda r: (r[1], r[0]), reverse=True))
