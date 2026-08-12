from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.meta_analysis import combine_effects
from statsmodels.stats.power import TTestIndPower
from statsmodels.tsa.arima.model import ARIMA


@dataclass(frozen=True)
class StatisticalResult:
    method: str
    estimate: float | None
    statistic: float | None
    p_value: float | None
    confidence_interval: tuple[float, float] | None
    assumptions: tuple[str, ...]
    diagnostics: dict[str, object]


def paired_t(a: Iterable[float], b: Iterable[float]) -> StatisticalResult:
    a, b = np.asarray(list(a), float), np.asarray(list(b), float)
    if len(a) != len(b) or len(a) < 3:
        raise ValueError("paired samples n>=3 required")
    d = a - b
    if float(np.std(d, ddof=1)) < 1e-15:
        diff = float(d.mean())
        stat = float("inf") if diff else 0.0
        p = 0.0 if diff else 1.0
        ci = (diff, diff)
        skew = 0.0
    else:
        r = st.ttest_rel(a, b)
        ci0 = st.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=st.sem(d))
        diff = float(d.mean())
        stat = float(r.statistic)
        p = float(r.pvalue)
        ci = (float(ci0[0]), float(ci0[1]))
        skew = float(st.skew(d))
    return StatisticalResult(
        "paired_t",
        diff,
        stat,
        p,
        ci,
        ("paired observations", "approximately normal paired differences"),
        {"n": len(d), "difference_skew": skew},
    )


def one_way_anova(*groups: Iterable[float]) -> StatisticalResult:
    gs = [np.asarray(list(g), float) for g in groups]
    if len(gs) < 2 or any(len(g) < 2 for g in gs):
        raise ValueError(">=2 groups with n>=2 required")
    r = st.f_oneway(*gs)
    allv = np.concatenate(gs)
    grand = allv.mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in gs)
    sst = sum((allv - grand) ** 2)
    eta = float(ssb / sst) if sst else 0.0
    return StatisticalResult(
        "one_way_anova",
        eta,
        float(r.statistic),
        float(r.pvalue),
        None,
        ("independent observations", "approximately normal residuals", "homoscedasticity"),
        {"eta_squared": eta, "levene_p": float(st.levene(*gs).pvalue)},
    )


def kruskal_wallis(*groups: Iterable[float]) -> StatisticalResult:
    gs = [np.asarray(list(g), float) for g in groups]
    r = st.kruskal(*gs)
    n = sum(len(g) for g in gs)
    k = len(gs)
    eps = float((r.statistic - k + 1) / (n - k)) if n > k else 0.0
    return StatisticalResult(
        "kruskal_wallis",
        eps,
        float(r.statistic),
        float(r.pvalue),
        None,
        ("independent observations", "ordinal/continuous outcome"),
        {"epsilon_squared": eps},
    )


def contingency_test(table: Sequence[Sequence[int]]) -> StatisticalResult:
    arr = np.asarray(table, int)
    if arr.shape == (2, 2) and np.any(arr < 5):
        odds, p = st.fisher_exact(arr)
        return StatisticalResult(
            "fisher_exact",
            float(odds),
            float(odds),
            float(p),
            None,
            ("independent counts", "fixed margins for exact interpretation"),
            {"used_exact": True},
        )
    chi, p, dof, expected = st.chi2_contingency(arr)
    n = arr.sum()
    phi2 = chi / n
    r, c = arr.shape
    v = float(np.sqrt(phi2 / max(1, min(r - 1, c - 1))))
    return StatisticalResult(
        "chi_square",
        v,
        float(chi),
        float(p),
        None,
        ("independent counts", "adequate expected counts"),
        {"dof": int(dof), "cramers_v": v, "min_expected": float(expected.min())},
    )


def poisson_glm(
    data: pd.DataFrame, formula: str, *, exposure: str | None = None
) -> dict[str, object]:
    exp = np.asarray(data[exposure], float) if exposure else None
    fit = smf.glm(formula, data=data, family=sm.families.Poisson(), exposure=exp).fit(
        cov_type="HC3"
    )
    return {
        "method": "poisson_glm_hc3",
        "n": int(fit.nobs),
        "coefficients": {k: float(v) for k, v in fit.params.items()},
        "incidence_rate_ratios": {k: float(np.exp(v)) for k, v in fit.params.items()},
        "p_values": {k: float(v) for k, v in fit.pvalues.items()},
        "pearson_dispersion": float(fit.pearson_chi2 / max(1, fit.df_resid)),
    }


def quantile_regression(data: pd.DataFrame, formula: str, *, q: float = 0.5) -> dict[str, object]:
    fit = smf.quantreg(formula, data).fit(q=q)
    return {
        "method": "quantile_regression",
        "quantile": q,
        "n": int(fit.nobs),
        "coefficients": {k: float(v) for k, v in fit.params.items()},
        "standard_errors": {k: float(v) for k, v in fit.bse.items()},
        "p_values": {k: float(v) for k, v in fit.pvalues.items()},
    }


def cox_ph(
    time: Iterable[float], event: Iterable[int], covariates: Sequence[Sequence[float]]
) -> dict[str, object]:
    t = np.asarray(list(time), float)
    e = np.asarray(list(event), int)
    x = np.asarray(covariates, float)
    if x.ndim == 1:
        x = x[:, None]
    fit = PHReg(t, x, status=e).fit()
    params = np.asarray(fit.params, float)
    se = np.asarray(fit.bse, float)
    return {
        "method": "cox_ph",
        "n": len(t),
        "coefficients": params.tolist(),
        "hazard_ratios": np.exp(params).tolist(),
        "standard_errors": se.tolist(),
        "events": int(e.sum()),
    }


def arima_forecast(
    series: Iterable[float], *, order: tuple[int, int, int] = (1, 0, 0), steps: int = 1
) -> dict[str, object]:
    y = np.asarray(list(series), float)
    if len(y) < 8:
        raise ValueError("ARIMA requires n>=8")
    fit = ARIMA(y, order=order).fit()
    fc = fit.get_forecast(steps=steps)
    ci = np.asarray(fc.conf_int())
    return {
        "method": "ARIMA",
        "order": order,
        "aic": float(fit.aic),
        "forecast": np.asarray(fc.predicted_mean).tolist(),
        "confidence_intervals": ci.tolist(),
        "residual_ljungbox_proxy": float(
            np.corrcoef(np.asarray(fit.resid)[:-1], np.asarray(fit.resid)[1:])[0, 1]
        )
        if len(fit.resid) > 2
        else 0.0,
    }


def random_effects_meta(effects: Iterable[float], variances: Iterable[float]) -> dict[str, object]:
    eff = np.asarray(list(effects), float)
    var = np.asarray(list(variances), float)
    if len(eff) != len(var) or len(eff) < 2:
        raise ValueError(">=2 aligned studies required")
    r = combine_effects(eff, var, method_re="iterated")
    return {
        "method": "random_effects_meta",
        "k": len(eff),
        "pooled_effect": float(r.mean_effect_re),
        "pooled_se": float(r.sd_eff_w_re),
        "tau2": float(r.tau2),
        "q": float(r.q),
        "i2": float(r.i2),
    }


def required_two_sample_n(
    effect_size: float, *, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0
) -> float:
    if effect_size <= 0:
        raise ValueError("effect size must be >0")
    return float(
        TTestIndPower().solve_power(
            effect_size=effect_size, alpha=alpha, power=power, ratio=ratio, alternative="two-sided"
        )
    )


def cluster_robust_ols(data: pd.DataFrame, formula: str, cluster: str) -> dict[str, object]:
    fit = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data[cluster]})
    return {
        "method": "OLS-cluster",
        "n": int(fit.nobs),
        "clusters": int(data[cluster].nunique()),
        "coefficients": {k: float(v) for k, v in fit.params.items()},
        "standard_errors": {k: float(v) for k, v in fit.bse.items()},
        "p_values": {k: float(v) for k, v in fit.pvalues.items()},
    }
