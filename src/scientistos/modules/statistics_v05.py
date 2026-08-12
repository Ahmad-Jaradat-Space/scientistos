from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor


@dataclass(frozen=True)
class ModelDiagnosticReport:
    n: int
    residual_normality_p: float | None
    heteroskedasticity_p: float | None
    max_cooks_distance: float | None
    max_vif: float | None
    influential_indices: tuple[int, ...]
    warnings: tuple[str, ...]


def ols_diagnostics(
    data: pd.DataFrame, formula: str
) -> tuple[dict[str, object], ModelDiagnosticReport]:
    fit = smf.ols(formula, data=data).fit()
    resid = np.asarray(fit.resid, float)
    exog = np.asarray(fit.model.exog, float)
    n = int(fit.nobs)
    normal_p = float(st.shapiro(resid).pvalue) if 3 <= n <= 5000 else None
    try:
        bp = het_breuschpagan(resid, exog)
        bp_p = float(bp[1])
    except Exception:
        bp_p = None
    influence = fit.get_influence()
    cooks = np.asarray(influence.cooks_distance[0], float)
    influential = tuple(int(i) for i in np.where(cooks > 4 / max(1, n))[0])
    vifs: list[float] = []
    if exog.shape[1] > 1:
        for i in range(1, exog.shape[1]):
            with contextlib.suppress(Exception):
                vifs.append(float(variance_inflation_factor(exog, i)))
    warnings: list[str] = []
    if bp_p is not None and bp_p < 0.05:
        warnings.append("heteroskedasticity detected; prefer robust covariance or respecification")
    if vifs and max(vifs) > 10:
        warnings.append("severe multicollinearity detected")
    if influential:
        warnings.append("influential observations detected")
    report = ModelDiagnosticReport(
        n=n,
        residual_normality_p=normal_p,
        heteroskedasticity_p=bp_p,
        max_cooks_distance=float(cooks.max()) if len(cooks) else None,
        max_vif=max(vifs) if vifs else None,
        influential_indices=influential,
        warnings=tuple(warnings),
    )
    model = {
        "method": "OLS",
        "n": n,
        "coefficients": {k: float(v) for k, v in fit.params.items()},
        "standard_errors": {k: float(v) for k, v in fit.bse.items()},
        "p_values": {k: float(v) for k, v in fit.pvalues.items()},
        "r_squared": float(fit.rsquared),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
    }
    return model, report


def mixed_effects_linear(
    data: pd.DataFrame, formula: str, group: str, *, re_formula: str | None = None
) -> dict[str, object]:
    fit = smf.mixedlm(formula, data=data, groups=data[group], re_formula=re_formula).fit(
        reml=True, method="lbfgs"
    )
    cov_re = np.asarray(fit.cov_re, float)
    return {
        "method": "linear_mixed_effects",
        "n": int(fit.nobs),
        "groups": int(data[group].nunique()),
        "fixed_effects": {k: float(v) for k, v in fit.fe_params.items()},
        "standard_errors": {k: float(v) for k, v in fit.bse_fe.items()},
        "random_effect_covariance": cov_re.tolist(),
        "converged": bool(fit.converged),
    }


def wilcoxon_signed_rank(a: Iterable[float], b: Iterable[float]) -> dict[str, float]:
    x, y = np.asarray(list(a), float), np.asarray(list(b), float)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("paired samples n>=3 required")
    r = st.wilcoxon(x, y, zero_method="wilcox")
    return {
        "statistic": float(r.statistic),
        "p_value": float(r.pvalue),
        "median_difference": float(np.median(x - y)),
    }


def friedman_test(*conditions: Iterable[float]) -> dict[str, float]:
    rows = [np.asarray(list(x), float) for x in conditions]
    if len(rows) < 3 or len({len(x) for x in rows}) != 1 or len(rows[0]) < 3:
        raise ValueError(">=3 aligned repeated conditions required")
    r = st.friedmanchisquare(*rows)
    return {"statistic": float(r.statistic), "p_value": float(r.pvalue), "n": float(len(rows[0]))}


def kaplan_meier(time: Iterable[float], event: Iterable[int]) -> dict[str, object]:
    t = np.asarray(list(time), float)
    e = np.asarray(list(event), int)
    if len(t) != len(e) or len(t) < 2 or np.any(t < 0) or not set(np.unique(e)).issubset({0, 1}):
        raise ValueError("valid aligned survival time/event arrays required")
    order = np.argsort(t)
    t, e = t[order], e[order]
    event_times = sorted(set(float(x) for x in t[e == 1]))
    surv = 1.0
    greenwood = 0.0
    rows = []
    for ti in event_times:
        at_risk = int(np.sum(t >= ti))
        d = int(np.sum((t == ti) & (e == 1)))
        if at_risk <= 0:
            continue
        surv *= 1 - d / at_risk
        if at_risk - d > 0:
            greenwood += d / (at_risk * (at_risk - d))
        se = surv * math.sqrt(greenwood) if greenwood > 0 else 0.0
        rows.append((ti, at_risk, d, surv, se))
    median = next((ti for ti, _, _, s, _ in rows if s <= 0.5), None)
    return {
        "method": "Kaplan-Meier",
        "n": len(t),
        "events": int(e.sum()),
        "curve": rows,
        "median_survival": median,
    }


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    p = np.asarray(list(p_values), float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be within [0,1]")
    return [float(x) for x in multipletests(p, method="holm")[1]]


def benjamini_yekutieli(p_values: Iterable[float]) -> list[float]:
    p = np.asarray(list(p_values), float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be within [0,1]")
    return [float(x) for x in multipletests(p, method="fdr_by")[1]]


def bca_bootstrap_ci(
    values: Iterable[float],
    statistic: Callable[[np.ndarray], float] = lambda x: float(np.mean(x)),
    *,
    confidence: float = 0.95,
    reps: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Bias-corrected and accelerated bootstrap interval for a one-sample statistic."""
    x = np.asarray(list(values), float)
    if len(x) < 5 or reps < 200:
        raise ValueError("BCa requires n>=5 and reps>=200")
    theta = float(statistic(x))
    rng = np.random.default_rng(seed)
    boots = np.asarray(
        [statistic(rng.choice(x, size=len(x), replace=True)) for _ in range(reps)], float
    )
    prop = np.clip(np.mean(boots < theta), 1 / (2 * reps), 1 - 1 / (2 * reps))
    z0 = float(st.norm.ppf(prop))
    jack = np.asarray([statistic(np.delete(x, i)) for i in range(len(x))], float)
    jbar = float(jack.mean())
    num = np.sum((jbar - jack) ** 3)
    den = 6 * (np.sum((jbar - jack) ** 2) ** 1.5)
    acc = float(num / den) if den > 0 else 0.0
    alpha = (1 - confidence) / 2
    qs = []
    for a in (alpha, 1 - alpha):
        z = float(st.norm.ppf(a))
        adj = st.norm.cdf(z0 + (z0 + z) / max(1e-12, 1 - acc * (z0 + z)))
        qs.append(float(np.clip(adj, 0, 1)))
    lo, hi = np.quantile(boots, qs)
    return float(lo), float(hi)


def diagnostic_method_recommendations(report: ModelDiagnosticReport) -> tuple[str, ...]:
    recs: list[str] = []
    if report.heteroskedasticity_p is not None and report.heteroskedasticity_p < 0.05:
        recs.extend(["HC3 robust covariance", "quantile regression", "variance model"])
    if report.max_vif is not None and report.max_vif > 10:
        recs.extend(["reduce collinearity", "regularization", "re-parameterize predictors"])
    if report.influential_indices:
        recs.extend(["influence sensitivity analysis", "robust regression"])
    return tuple(dict.fromkeys(recs))
