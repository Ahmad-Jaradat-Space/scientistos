from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.optimize as opt
import statsmodels.formula.api as smf
from scipy.special import expit, logsumexp
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import SplineTransformer, StandardScaler


@dataclass(frozen=True)
class LatentClassResult:
    class_weights: tuple[float, ...]
    item_probabilities: tuple[tuple[float, ...], ...]
    log_likelihood: float
    bic: float
    posterior: np.ndarray
    converged: bool


def latent_class_binary(
    data: Sequence[Sequence[int]],
    *,
    classes: int = 2,
    max_iter: int = 500,
    tol: float = 1e-7,
    seed: int = 0,
) -> LatentClassResult:
    """Bernoulli latent-class model fitted by EM for binary/categorical indicators."""
    x = np.asarray(data, float)
    if (
        x.ndim != 2
        or x.shape[0] < 20
        or classes < 2
        or classes >= x.shape[0]
        or not np.all((x == 0) | (x == 1))
    ):
        raise ValueError("binary N x P data and sensible class count required")
    rng = np.random.default_rng(seed)
    n, p = x.shape
    weights = np.full(classes, 1 / classes)
    theta = rng.uniform(0.2, 0.8, size=(classes, p))
    prev = -np.inf
    converged = False
    for _ in range(max_iter):
        logp = np.log(weights + 1e-15)[None, :] + np.sum(
            x[:, None, :] * np.log(theta[None, :, :] + 1e-15)
            + (1 - x[:, None, :]) * np.log(1 - theta[None, :, :] + 1e-15),
            axis=2,
        )
        ll = float(np.sum(logsumexp(logp, axis=1)))
        resp = np.exp(logp - logsumexp(logp, axis=1)[:, None])
        nk = resp.sum(axis=0) + 1e-12
        weights = nk / n
        theta = (resp.T @ x) / nk[:, None]
        theta = np.clip(theta, 1e-6, 1 - 1e-6)
        if abs(ll - prev) < tol:
            converged = True
            prev = ll
            break
        prev = ll
    params = (classes - 1) + classes * p
    bic = -2 * prev + params * np.log(n)
    return LatentClassResult(
        tuple(map(float, weights)),
        tuple(tuple(map(float, row)) for row in theta),
        float(prev),
        float(bic),
        resp,
        converged,
    )


@dataclass(frozen=True)
class MixtureRegressionResult:
    weights: tuple[float, ...]
    coefficients: tuple[tuple[float, ...], ...]
    sigmas: tuple[float, ...]
    log_likelihood: float
    bic: float
    responsibilities: np.ndarray
    converged: bool


def finite_mixture_regression(
    outcome: Sequence[float],
    predictors: Sequence[Sequence[float]],
    *,
    components: int = 2,
    max_iter: int = 400,
    tol: float = 1e-7,
    seed: int = 0,
) -> MixtureRegressionResult:
    y = np.asarray(outcome, float)
    x = np.asarray(predictors, float)
    if x.ndim == 1:
        x = x[:, None]
    if len(y) != x.shape[0] or len(y) < 30 or components < 2:
        raise ValueError("aligned sample and >=2 components required")
    X = np.column_stack([np.ones(len(y)), x])
    n, k = X.shape
    rng = np.random.default_rng(seed)
    weights = np.full(components, 1 / components)
    beta = np.vstack(
        [
            np.linalg.lstsq(X, y + rng.normal(scale=np.std(y) * 0.05, size=n), rcond=None)[0]
            for _ in range(components)
        ]
    )
    sigma = np.full(components, max(float(np.std(y)), 1e-3))
    prev = -np.inf
    converged = False
    for _ in range(max_iter):
        mu = X @ beta.T
        logp = (
            np.log(weights + 1e-15)[None, :]
            - 0.5 * np.log(2 * np.pi * sigma**2)[None, :]
            - 0.5 * ((y[:, None] - mu) / sigma[None, :]) ** 2
        )
        ll = float(np.sum(logsumexp(logp, axis=1)))
        resp = np.exp(logp - logsumexp(logp, axis=1)[:, None])
        nk = resp.sum(axis=0) + 1e-12
        weights = nk / n
        for j in range(components):
            sw = np.sqrt(resp[:, j])[:, None]
            beta[j] = np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)[0]
            resid = y - X @ beta[j]
            sigma[j] = max(float(np.sqrt(np.sum(resp[:, j] * resid**2) / nk[j])), 1e-6)
        if abs(ll - prev) < tol:
            converged = True
            prev = ll
            break
        prev = ll
    params = (components - 1) + components * k + components
    bic = -2 * prev + params * np.log(n)
    return MixtureRegressionResult(
        tuple(map(float, weights)),
        tuple(tuple(map(float, b)) for b in beta),
        tuple(map(float, sigma)),
        float(prev),
        float(bic),
        resp,
        converged,
    )


def specification_curve(
    data: pd.DataFrame, formulas: Sequence[str], *, term: str
) -> dict[str, object]:
    """Fit a predeclared multiverse of OLS specifications and expose the full coefficient curve."""
    if not formulas:
        raise ValueError("at least one formula required")
    rows = []
    for formula in formulas:
        fit = smf.ols(formula, data=data).fit(cov_type="HC3")
        if term not in fit.params:
            raise ValueError(f"{term!r} absent from specification {formula!r}")
        rows.append(
            {
                "formula": formula,
                "estimate": float(fit.params[term]),
                "standard_error": float(fit.bse[term]),
                "p_value": float(fit.pvalues[term]),
                "n": int(fit.nobs),
            }
        )
    est = np.asarray([r["estimate"] for r in rows], float)
    return {
        "method": "specification_curve",
        "term": term,
        "specifications": rows,
        "median_estimate": float(np.median(est)),
        "positive_fraction": float(np.mean(est > 0)),
        "negative_fraction": float(np.mean(est < 0)),
    }


def bayesian_logistic_laplace(
    outcome: Sequence[int], predictors: Sequence[Sequence[float]], *, prior_sd: float = 5.0
) -> dict[str, object]:
    """Bayesian logistic regression using a Gaussian prior and Laplace posterior approximation."""
    y = np.asarray(outcome, float)
    x = np.asarray(predictors, float)
    if x.ndim == 1:
        x = x[:, None]
    if len(y) != x.shape[0] or set(np.unique(y)) != {0.0, 1.0} or prior_sd <= 0:
        raise ValueError("binary aligned data and positive prior_sd required")
    X = np.column_stack([np.ones(len(y)), x])
    precision = 1 / prior_sd**2

    def nlp(beta):
        eta = X @ beta
        return float(np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * precision * np.sum(beta**2))

    def grad(beta):
        return X.T @ (expit(X @ beta) - y) + precision * beta

    fit = opt.minimize(nlp, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    beta = np.asarray(fit.x, float)
    p = expit(X @ beta)
    H = X.T @ (X * (p * (1 - p))[:, None]) + precision * np.eye(X.shape[1])
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.diag(cov))
    return {
        "method": "bayesian_logistic_laplace",
        "map": beta.tolist(),
        "posterior_sd": se.tolist(),
        "covariance": cov.tolist(),
        "converged": bool(fit.success),
        "prior_sd": float(prior_sd),
        "warning": "Laplace approximation; use full MCMC when posterior non-Gaussianity matters",
    }


def principal_components(
    data: Sequence[Sequence[float]], *, components: int | None = None, standardize: bool = True
) -> dict[str, object]:
    x = np.asarray(data, float)
    if x.ndim != 2 or x.shape[0] < 3:
        raise ValueError("2-D data required")
    z = StandardScaler().fit_transform(x) if standardize else x
    pca = PCA(n_components=components).fit(z)
    return {
        "method": "PCA",
        "components": pca.components_.tolist(),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "singular_values": pca.singular_values_.tolist(),
        "standardized": standardize,
    }


def partial_least_squares(
    outcome: Sequence[float], predictors: Sequence[Sequence[float]], *, components: int = 2
) -> dict[str, object]:
    y = np.asarray(outcome, float)
    x = np.asarray(predictors, float)
    if x.ndim != 2 or len(y) != x.shape[0]:
        raise ValueError("aligned matrix required")
    model = PLSRegression(n_components=components, scale=True).fit(x, y)
    pred = model.predict(x).reshape(-1)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    return {
        "method": "PLS",
        "components": components,
        "coefficients": np.asarray(model.coef_).reshape(-1).tolist(),
        "rmse_in_sample": rmse,
        "warning": "report cross-validated performance for predictive claims",
    }


def spline_additive_regression(
    outcome: Sequence[float],
    predictors: Sequence[Sequence[float]],
    *,
    knots: int = 6,
    degree: int = 3,
    alphas: Sequence[float] = (0.01, 0.1, 1, 10),
) -> dict[str, object]:
    """Spline additive predictive model with ridge regularization and generalized CV."""
    y = np.asarray(outcome, float)
    x = np.asarray(predictors, float)
    if x.ndim == 1:
        x = x[:, None]
    if len(y) != x.shape[0] or len(y) < 20:
        raise ValueError("aligned n>=20 required")
    basis = SplineTransformer(n_knots=knots, degree=degree, include_bias=False).fit_transform(x)
    model = RidgeCV(alphas=np.asarray(alphas, float)).fit(basis, y)
    pred = model.predict(basis)
    return {
        "method": "spline_additive_regression",
        "alpha": float(model.alpha_),
        "rmse_in_sample": float(np.sqrt(np.mean((pred - y) ** 2))),
        "basis_features": int(basis.shape[1]),
        "warning": "predictive spline model; use holdout/CV and do not treat coefficients as classical GAM inference",
    }


def observed_path_model(
    data: pd.DataFrame, equations: Mapping[str, Sequence[str]]
) -> dict[str, object]:
    """Observed-variable path model as a system of HC3 OLS equations (no latent-variable SEM claim)."""
    if not equations:
        raise ValueError("path equations required")
    fits = {}
    for outcome, predictors in equations.items():
        formula = f"{outcome} ~ " + " + ".join(predictors)
        fit = smf.ols(formula, data=data).fit(cov_type="HC3")
        fits[outcome] = {
            "formula": formula,
            "coefficients": {k: float(v) for k, v in fit.params.items()},
            "standard_errors": {k: float(v) for k, v in fit.bse.items()},
            "r_squared": float(fit.rsquared),
        }
    return {
        "method": "observed_path_model",
        "equations": fits,
        "warning": "observed-variable path analysis only; not latent SEM and no global SEM fit indices",
    }
