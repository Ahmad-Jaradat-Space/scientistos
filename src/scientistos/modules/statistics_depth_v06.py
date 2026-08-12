from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests


def multinomial_logit(
    data: pd.DataFrame, outcome: str, predictors: Sequence[str]
) -> dict[str, object]:
    y = pd.Categorical(data[outcome]).codes
    X = sm.add_constant(data[list(predictors)].astype(float), has_constant="add")
    fit = MNLogit(y, X).fit(disp=False)
    return {
        "method": "multinomial_logit",
        "classes": list(map(str, pd.Categorical(data[outcome]).categories)),
        "coefficients": np.asarray(fit.params).tolist(),
        "standard_errors": np.asarray(fit.bse).tolist(),
        "llf": float(fit.llf),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "n": int(fit.nobs),
    }


def ordinal_logit(data: pd.DataFrame, outcome: str, predictors: Sequence[str]) -> dict[str, object]:
    y = pd.Categorical(data[outcome], ordered=True).codes
    X = data[list(predictors)].astype(float)
    fit = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False)
    return {
        "method": "ordinal_logit",
        "parameters": {k: float(v) for k, v in fit.params.items()},
        "standard_errors": {k: float(v) for k, v in fit.bse.items()},
        "llf": float(fit.llf),
        "aic": float(fit.aic),
        "n": int(fit.nobs),
        "assumption": "proportional odds / parallel slopes",
    }


def zero_inflated_poisson(
    data: pd.DataFrame, outcome: str, predictors: Sequence[str]
) -> dict[str, object]:
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    X = sm.add_constant(data[list(predictors)].astype(float), has_constant="add")
    y = data[outcome].astype(float)
    fit = ZeroInflatedPoisson(y, X, exog_infl=X, inflation="logit").fit(disp=0, maxiter=300)
    return {
        "method": "zero_inflated_poisson",
        "parameters": {k: float(v) for k, v in fit.params.items()},
        "standard_errors": {k: float(v) for k, v in fit.bse.items()},
        "aic": float(fit.aic),
        "llf": float(fit.llf),
        "converged": bool(fit.mle_retvals.get("converged", False)),
    }


def factor_analysis(
    data: Sequence[Sequence[float]], *, factors: int = 2, seed: int = 0
) -> dict[str, object]:
    x = np.asarray(data, float)
    if x.ndim != 2 or x.shape[0] < 10 or not 1 <= factors < x.shape[1]:
        raise ValueError("N x P data and 1<=factors<P required")
    z = (x - x.mean(0)) / np.where(x.std(0, ddof=1) > 0, x.std(0, ddof=1), 1)
    fa = FactorAnalysis(n_components=factors, random_state=seed).fit(z)
    return {
        "method": "factor_analysis",
        "loadings": fa.components_.T.tolist(),
        "noise_variance": fa.noise_variance_.tolist(),
        "log_likelihood": float(fa.score(z) * len(z)),
        "factors": factors,
    }


def rubins_rules(estimates: Sequence[float], variances: Sequence[float]) -> dict[str, float]:
    q = np.asarray(estimates, float)
    u = np.asarray(variances, float)
    if len(q) < 2 or len(q) != len(u):
        raise ValueError(">=2 aligned imputations required")
    qbar = float(q.mean())
    ubar = float(u.mean())
    b = float(q.var(ddof=1))
    total = ubar + (1 + 1 / len(q)) * b
    r = ((1 + 1 / len(q)) * b / ubar) if ubar > 0 else math.inf
    df = (len(q) - 1) * (1 + 1 / r) ** 2 if r > 0 and math.isfinite(r) else math.inf
    return {
        "estimate": qbar,
        "within_variance": ubar,
        "between_variance": b,
        "total_variance": float(total),
        "standard_error": float(math.sqrt(max(total, 0))),
        "df": float(df),
    }


def holm_bonferroni(p_values: Sequence[float]) -> tuple[float, ...]:
    p = np.asarray(p_values, float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values in [0,1]")
    return tuple(map(float, multipletests(p, method="holm")[1]))


def benjamini_yekutieli(p_values: Sequence[float]) -> tuple[float, ...]:
    p = np.asarray(p_values, float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values in [0,1]")
    return tuple(map(float, multipletests(p, method="fdr_by")[1]))


@dataclass(frozen=True)
class SurvivalCurve:
    times: tuple[float, ...]
    survival: tuple[float, ...]
    at_risk: tuple[int, ...]
    events: tuple[int, ...]


def kaplan_meier(time: Sequence[float], event: Sequence[int]) -> SurvivalCurve:
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    if len(t) != len(e) or len(t) < 2 or np.any(t < 0) or not set(np.unique(e)).issubset({0, 1}):
        raise ValueError("aligned nonnegative time and binary event required")
    unique = np.sort(np.unique(t[e == 1]))
    s = 1.0
    ts = []
    ss = []
    risks = []
    events = []
    for u in unique:
        n = int(np.sum(t >= u))
        d = int(np.sum((t == u) & (e == 1)))
        if n:
            s *= 1 - d / n
        ts.append(float(u))
        ss.append(float(s))
        risks.append(n)
        events.append(d)
    return SurvivalCurve(tuple(ts), tuple(ss), tuple(risks), tuple(events))


def logrank_test(
    time: Sequence[float], event: Sequence[int], group: Sequence[int]
) -> dict[str, float]:
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    g = np.asarray(group, int)
    if not (len(t) == len(e) == len(g)) or len(np.unique(g)) != 2:
        raise ValueError("aligned two-group data required")
    groups = np.unique(g)
    O = E = V = 0.0  # noqa: E741 - O/E/V are standard log-rank notation
    for u in np.sort(np.unique(t[e == 1])):
        risk = t >= u
        d = (t == u) & (e == 1)
        n = int(risk.sum())
        dt = int(d.sum())
        n1 = int((risk & (g == groups[1])).sum())
        d1 = int((d & (g == groups[1])).sum())
        if n > 0:
            E += dt * n1 / n
        if n > 1:
            V += dt * (n - dt) * n1 * (n - n1) / (n * n * (n - 1))
        O += d1  # noqa: E741
    z = (O - E) / math.sqrt(V) if V > 0 else 0.0
    chi = z * z
    p = float(st.chi2.sf(chi, 1))
    return {"chi_square": float(chi), "p_value": p, "observed_minus_expected": float(O - E)}


def calibration_metrics(
    y_true: Sequence[int], probability: Sequence[float], *, bins: int = 10
) -> dict[str, float]:
    y = np.asarray(y_true, float)
    p = np.asarray(probability, float)
    if len(y) != len(p) or np.any((p < 0) | (p > 1)):
        raise ValueError("aligned probabilities required")
    brier = float(np.mean((p - y) ** 2))
    ll = float(log_loss(y, p, labels=[0, 1]))
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < (edges[i + 1] if i < bins - 1 else edges[i + 1] + 1e-12))
        if m.any():
            ece += m.mean() * abs(float(y[m].mean() - p[m].mean()))
    return {"brier": brier, "log_loss": ll, "ece": float(ece)}


def nested_cv_score(
    estimator_factory,
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    outer_folds: int = 5,
    seed: int = 0,
) -> dict[str, object]:
    """Leakage-resistant outer CV contract for estimator factories exposing fit/predict."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if len(y) != len(X) or len(y) < outer_folds * 2:
        raise ValueError("insufficient aligned data")
    kf = KFold(outer_folds, shuffle=True, random_state=seed)
    scores = []
    for tr, te in kf.split(X):
        est = estimator_factory()
        est.fit(X[tr], y[tr])
        pred = np.asarray(est.predict(X[te]), float)
        scores.append(float(np.sqrt(np.mean((pred - y[te]) ** 2))))
    return {
        "method": "nested_outer_cv",
        "rmse_by_fold": scores,
        "mean_rmse": float(np.mean(scores)),
        "sd_rmse": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
    }
