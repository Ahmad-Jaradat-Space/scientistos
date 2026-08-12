from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.tsa.holtwinters import ExponentialSmoothing


@dataclass(frozen=True)
class BayesianLinearResult:
    posterior_mean: tuple[float, ...]
    posterior_covariance: tuple[tuple[float, ...], ...]
    sigma2_posterior_mean: float
    assumptions: tuple[str, ...]


def bayesian_linear_regression(
    y: Iterable[float],
    X: Sequence[Sequence[float]],
    *,
    prior_variance: float = 100.0,
    a0: float = 2.0,
    b0: float = 1.0,
) -> BayesianLinearResult:
    """Conjugate normal-inverse-gamma Bayesian linear regression."""
    yv = np.asarray(list(y), float)
    xv = np.asarray(X, float)
    if xv.ndim == 1:
        xv = xv[:, None]
    if len(yv) != xv.shape[0] or len(yv) < xv.shape[1] + 3:
        raise ValueError("insufficient aligned observations")
    X1 = np.column_stack([np.ones(len(yv)), xv])
    p = X1.shape[1]
    V0 = np.eye(p) * prior_variance
    V0i = np.linalg.inv(V0)
    Vn = np.linalg.inv(V0i + X1.T @ X1)
    mn = Vn @ (X1.T @ yv)
    an = a0 + len(yv) / 2
    bn = b0 + 0.5 * (yv @ yv - mn @ np.linalg.inv(Vn) @ mn)
    sigma2 = float(bn / (an - 1))
    cov = Vn * sigma2
    return BayesianLinearResult(
        tuple(map(float, mn)),
        tuple(tuple(map(float, row)) for row in cov),
        sigma2,
        ("Gaussian linear likelihood", "normal-inverse-gamma prior", "independent residuals"),
    )


def robust_regression(data: pd.DataFrame, formula: str) -> dict[str, object]:
    model = smf.rlm(formula, data=data, M=sm.robust.norms.HuberT()).fit()
    return {
        "method": "Huber_RLM",
        "n": int(model.nobs),
        "coefficients": {k: float(v) for k, v in model.params.items()},
        "standard_errors": {k: float(v) for k, v in model.bse.items()},
        "scale": float(model.scale),
    }


def negative_binomial_glm(data: pd.DataFrame, formula: str) -> dict[str, object]:
    fit = smf.glm(formula, data=data, family=sm.families.NegativeBinomial(alpha=1.0)).fit(
        cov_type="HC3"
    )
    return {
        "method": "negative_binomial_glm",
        "n": int(fit.nobs),
        "coefficients": {k: float(v) for k, v in fit.params.items()},
        "incidence_rate_ratios": {k: float(np.exp(v)) for k, v in fit.params.items()},
        "p_values": {k: float(v) for k, v in fit.pvalues.items()},
    }


def gee_gaussian(data: pd.DataFrame, formula: str, cluster: str) -> dict[str, object]:
    model = GEE.from_formula(
        formula, groups=cluster, data=data, cov_struct=Exchangeable(), family=sm.families.Gaussian()
    ).fit()
    return {
        "method": "GEE_gaussian_exchangeable",
        "n": int(model.nobs),
        "clusters": int(data[cluster].nunique()),
        "coefficients": {k: float(v) for k, v in model.params.items()},
        "standard_errors": {k: float(v) for k, v in model.bse.items()},
    }


def holt_winters_forecast(
    series: Iterable[float],
    *,
    steps: int = 3,
    trend: str | None = "add",
    seasonal: str | None = None,
    seasonal_periods: int | None = None,
) -> dict[str, object]:
    y = np.asarray(list(series), float)
    if len(y) < 8:
        raise ValueError("series n>=8 required")
    fit = ExponentialSmoothing(
        y,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    ).fit(optimized=True)
    return {
        "method": "Holt_Winters",
        "forecast": np.asarray(fit.forecast(steps)).tolist(),
        "sse": float(fit.sse),
        "aic": float(fit.aic),
    }


def loess_smoother(x: Iterable[float], y: Iterable[float], *, frac: float = 0.3) -> np.ndarray:
    xv = np.asarray(list(x), float)
    yv = np.asarray(list(y), float)
    if len(xv) != len(yv):
        raise ValueError("aligned x/y required")
    return np.asarray(lowess(yv, xv, frac=frac, return_sorted=True))


def spectral_density(series: Iterable[float], *, sampling_rate: float = 1.0) -> dict[str, object]:
    y = np.asarray(list(series), float)
    y = y - np.mean(y)
    n = len(y)
    if n < 8:
        raise ValueError("series n>=8 required")
    freq = np.fft.rfftfreq(n, d=1 / sampling_rate)
    power = (np.abs(np.fft.rfft(y)) ** 2) / n
    peak = int(np.argmax(power[1:]) + 1) if len(power) > 1 else 0
    return {
        "method": "periodogram",
        "frequencies": freq.tolist(),
        "power": power.tolist(),
        "peak_frequency": float(freq[peak]),
        "peak_power": float(power[peak]),
    }


def morans_i(values: Iterable[float], weights: Sequence[Sequence[float]]) -> float:
    x = np.asarray(list(values), float)
    w = np.asarray(weights, float)
    if w.shape != (len(x), len(x)):
        raise ValueError("weights must be NxN")
    z = x - x.mean()
    s0 = w.sum()
    if s0 == 0 or np.sum(z * z) == 0:
        raise ValueError("degenerate weights/values")
    return float(len(x) / s0 * (z @ w @ z) / (z @ z))


def multiple_imputation_mean(
    data: pd.DataFrame, column: str, *, m: int = 5, seed: int = 0
) -> dict[str, object]:
    """Simple stochastic normal imputation baseline with Rubin pooling for a mean estimand."""
    x = np.asarray(data[column], float)
    obs = x[~np.isnan(x)]
    if len(obs) < 3:
        raise ValueError("need >=3 observed values")
    rng = np.random.default_rng(seed)
    means = []
    within = []
    for _ in range(m):
        arr = x.copy()
        miss = np.isnan(arr)
        arr[miss] = rng.normal(obs.mean(), obs.std(ddof=1), size=miss.sum())
        means.append(float(arr.mean()))
        within.append(float(arr.var(ddof=1) / len(arr)))
    q = float(np.mean(means))
    u = float(np.mean(within))
    b = float(np.var(means, ddof=1)) if m > 1 else 0.0
    total = u + (1 + 1 / m) * b
    return {
        "method": "multiple_imputation_mean",
        "m": m,
        "estimate": q,
        "standard_error": float(np.sqrt(total)),
        "missing_fraction": float(np.isnan(x).mean()),
    }
