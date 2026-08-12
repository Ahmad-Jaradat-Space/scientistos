from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CausalEstimate:
    estimand: str
    estimate: float
    standard_error: float | None
    assumptions: tuple[str, ...]
    diagnostics: dict[str, float | str | bool]


@dataclass(frozen=True)
class DAG:
    edges: tuple[tuple[str, str], ...]

    def parents(self, node: str) -> set[str]:
        return {a for a, b in self.edges if b == node}

    def ancestors(self, node: str) -> set[str]:
        found: set[str] = set()
        frontier = list(self.parents(node))
        while frontier:
            x = frontier.pop()
            if x in found:
                continue
            found.add(x)
            frontier.extend(self.parents(x) - found)
        return found

    def plausible_backdoor_set(self, treatment: str, outcome: str) -> tuple[str, ...]:
        """Conservative candidate adjustment set: observed common ancestors only.

        This is intentionally not a complete d-separation solver. It refuses to present graph
        heuristics as identification proof and is mainly useful for surfacing candidate confounders.
        """
        common = self.ancestors(treatment) & self.ancestors(outcome)
        descendants_of_treatment = {b for a, b in self.edges if a == treatment}
        return tuple(sorted(common - descendants_of_treatment))


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if X.ndim == 1:
        X = X[:, None]
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    dof = max(1, len(y) - X1.shape[1])
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.pinv(X1.T @ X1)
    return beta, cov


def adjusted_ate(
    outcome: Iterable[float], treatment: Iterable[float], covariates: Iterable[Iterable[float]] = ()
) -> CausalEstimate:
    y = np.asarray(list(outcome), dtype=float)
    t = np.asarray(list(treatment), dtype=float)
    c = np.asarray(list(covariates), dtype=float)
    if len(y) != len(t) or len(y) < 4:
        raise ValueError("outcome/treatment lengths must match and n>=4")
    if c.size:
        if c.ndim == 1:
            c = c[:, None]
        if c.shape[0] != len(y):
            raise ValueError("covariate rows must equal n")
        X = np.column_stack([t, c])
    else:
        X = t[:, None]
    beta, cov = _ols(y, X)
    return CausalEstimate(
        estimand="ATE under conditional ignorability and linear outcome model",
        estimate=float(beta[1]),
        standard_error=float(np.sqrt(max(0.0, cov[1, 1]))),
        assumptions=("consistency", "positivity", "conditional ignorability", "model adequacy"),
        diagnostics={"n": float(len(y)), "treated_fraction": float(np.mean(t > 0.5))},
    )


def difference_in_differences(
    y: Iterable[float], treated: Iterable[int], post: Iterable[int]
) -> CausalEstimate:
    yv = np.asarray(list(y), dtype=float)
    tv = np.asarray(list(treated), dtype=float)
    pv = np.asarray(list(post), dtype=float)
    if not (len(yv) == len(tv) == len(pv)) or len(yv) < 8:
        raise ValueError("DiD vectors must have equal length and n>=8")
    interaction = tv * pv
    beta, cov = _ols(yv, np.column_stack([tv, pv, interaction]))
    cells = {(int(t), int(p)): int(np.sum((tv == t) & (pv == p))) for t in (0, 1) for p in (0, 1)}
    return CausalEstimate(
        estimand="ATT under parallel trends",
        estimate=float(beta[3]),
        standard_error=float(np.sqrt(max(0.0, cov[3, 3]))),
        assumptions=("parallel trends", "no anticipation", "stable composition", "SUTVA"),
        diagnostics={
            "cell_sizes": str(cells),
            "all_cells_nonempty": all(v > 0 for v in cells.values()),
        },
    )


def instrumental_variables_2sls(
    y: Iterable[float],
    treatment: Iterable[float],
    instrument: Iterable[float],
    covariates: Iterable[Iterable[float]] = (),
) -> CausalEstimate:
    yv = np.asarray(list(y), dtype=float)
    tv = np.asarray(list(treatment), dtype=float)
    zv = np.asarray(list(instrument), dtype=float)
    cv = np.asarray(list(covariates), dtype=float)
    if not (len(yv) == len(tv) == len(zv)) or len(yv) < 8:
        raise ValueError("IV vectors must have equal length and n>=8")
    Z = zv[:, None] if not cv.size else np.column_stack([zv, cv if cv.ndim > 1 else cv[:, None]])
    b1, _ = _ols(tv, Z)
    Z1 = np.column_stack([np.ones(len(zv)), Z])
    fitted = Z1 @ b1
    X2 = (
        fitted[:, None]
        if not cv.size
        else np.column_stack([fitted, cv if cv.ndim > 1 else cv[:, None]])
    )
    b2, cov2 = _ols(yv, X2)
    # First-stage partial strength proxy (not a full robust first-stage F with controls).
    corr = float(np.corrcoef(zv, tv)[0, 1]) if np.std(zv) and np.std(tv) else 0.0
    return CausalEstimate(
        estimand="LATE under valid instrument assumptions",
        estimate=float(b2[1]),
        standard_error=float(np.sqrt(max(0.0, cov2[1, 1]))),
        assumptions=(
            "relevance",
            "exclusion restriction",
            "instrument independence",
            "monotonicity",
        ),
        diagnostics={
            "instrument_treatment_correlation": corr,
            "weak_instrument_warning": abs(corr) < 0.1,
        },
    )


def regression_discontinuity(
    y: Iterable[float], running: Iterable[float], cutoff: float, bandwidth: float
) -> CausalEstimate:
    yv = np.asarray(list(y), dtype=float)
    rv = np.asarray(list(running), dtype=float)
    mask = np.abs(rv - cutoff) <= bandwidth
    if int(mask.sum()) < 8:
        raise ValueError("too few observations inside bandwidth")
    x = rv[mask] - cutoff
    d = (x >= 0).astype(float)
    beta, cov = _ols(yv[mask], np.column_stack([d, x, d * x]))
    return CausalEstimate(
        estimand="local treatment effect at cutoff",
        estimate=float(beta[1]),
        standard_error=float(np.sqrt(max(0.0, cov[1, 1]))),
        assumptions=(
            "continuity at cutoff",
            "no precise manipulation",
            "local specification adequacy",
        ),
        diagnostics={"n_bandwidth": float(mask.sum()), "bandwidth": float(bandwidth)},
    )


def e_value(risk_ratio: float) -> float:
    """VanderWeele-Ding E-value for RR>=1, useful as an unmeasured-confounding sensitivity summary."""
    if risk_ratio < 1:
        risk_ratio = 1 / risk_ratio
    if risk_ratio <= 0:
        raise ValueError("risk ratio must be positive")
    return float(risk_ratio + np.sqrt(risk_ratio * (risk_ratio - 1)))


def doubly_robust_ate(
    outcome: Iterable[float], treatment: Iterable[int], covariates: Iterable[Iterable[float]]
) -> CausalEstimate:
    """Augmented inverse-probability weighted ATE with simple logistic/linear nuisance models.

    Intended as a transparent baseline. For publication work, cross-fitting/TMLE and domain-specific
    diagnostics should be preferred when sample size and design permit.
    """
    import statsmodels.api as sm

    y = np.asarray(list(outcome), float)
    t = np.asarray(list(treatment), float)
    x = np.asarray(list(covariates), float)
    if x.ndim == 1:
        x = x[:, None]
    if not (len(y) == len(t) == x.shape[0]) or len(y) < 10:
        raise ValueError("matching n>=10 required")
    X = sm.add_constant(x, has_constant="add")
    prop = sm.GLM(t, X, family=sm.families.Binomial()).fit().predict(X)
    prop = np.clip(prop, 0.01, 0.99)
    X1 = sm.add_constant(np.column_stack([np.ones(len(t)), x]), has_constant="add")
    X0 = sm.add_constant(np.column_stack([np.zeros(len(t)), x]), has_constant="add")
    Xobs = sm.add_constant(np.column_stack([t, x]), has_constant="add")
    out = sm.OLS(y, Xobs).fit()
    m1 = out.predict(X1)
    m0 = out.predict(X0)
    pseudo = (m1 - m0) + t * (y - m1) / prop - (1 - t) * (y - m0) / (1 - prop)
    est = float(np.mean(pseudo))
    se = float(np.std(pseudo, ddof=1) / np.sqrt(len(pseudo)))
    return CausalEstimate(
        "ATE via augmented inverse-probability weighting",
        est,
        se,
        (
            "consistency",
            "conditional ignorability",
            "positivity",
            "one nuisance model correctly specified",
        ),
        {
            "n": float(len(y)),
            "min_propensity": float(prop.min()),
            "max_propensity": float(prop.max()),
            "positivity_warning": bool(prop.min() < 0.05 or prop.max() > 0.95),
        },
    )


def placebo_did(
    y: Iterable[float], treated: Iterable[int], post_placebo: Iterable[int]
) -> CausalEstimate:
    estimate = difference_in_differences(y, treated, post_placebo)
    return CausalEstimate(
        "placebo DiD effect (should be near zero)",
        estimate.estimate,
        estimate.standard_error,
        estimate.assumptions,
        {**estimate.diagnostics, "placebo": True},
    )
