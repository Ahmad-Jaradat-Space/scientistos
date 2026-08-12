from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
import statsmodels.formula.api as smf


@dataclass(frozen=True)
class TestResult:
    method: str
    statistic: float
    p_value: float
    effect: float | None
    confidence_interval: tuple[float, float] | None
    diagnostics: dict[str, float | str | bool]


def welch_t_test(a: Iterable[float], b: Iterable[float], confidence: float = 0.95) -> TestResult:
    aa, bb = np.asarray(list(a), float), np.asarray(list(b), float)
    if len(aa) < 2 or len(bb) < 2:
        raise ValueError("need >=2 observations per group")
    res = st.ttest_ind(aa, bb, equal_var=False)
    diff = float(aa.mean() - bb.mean())
    va, vb = aa.var(ddof=1), bb.var(ddof=1)
    se = np.sqrt(va / len(aa) + vb / len(bb))
    df = (va / len(aa) + vb / len(bb)) ** 2 / (
        (va / len(aa)) ** 2 / (len(aa) - 1) + (vb / len(bb)) ** 2 / (len(bb) - 1)
    )
    q = st.t.ppf(0.5 + confidence / 2, df)
    return TestResult(
        "welch_t",
        float(res.statistic),
        float(res.pvalue),
        diff,
        (float(diff - q * se), float(diff + q * se)),
        {"df": float(df)},
    )


def mann_whitney(a: Iterable[float], b: Iterable[float]) -> TestResult:
    aa, bb = np.asarray(list(a), float), np.asarray(list(b), float)
    res = st.mannwhitneyu(aa, bb, alternative="two-sided")
    # Rank-biserial correlation based on U.
    rbc = 2 * float(res.statistic) / (len(aa) * len(bb)) - 1
    return TestResult(
        "mann_whitney",
        float(res.statistic),
        float(res.pvalue),
        rbc,
        None,
        {"effect_type": "rank_biserial"},
    )


def correlation_test(
    x: Iterable[float], y: Iterable[float], *, method: str = "pearson"
) -> TestResult:
    xx, yy = np.asarray(list(x), float), np.asarray(list(y), float)
    if len(xx) != len(yy) or len(xx) < 4:
        raise ValueError("matched vectors n>=4 required")
    if method == "pearson":
        r = st.pearsonr(xx, yy)
    elif method == "spearman":
        r = st.spearmanr(xx, yy)
    else:
        raise ValueError("method must be pearson or spearman")
    return TestResult(
        method, float(r.statistic), float(r.pvalue), float(r.statistic), None, {"n": float(len(xx))}
    )


def robust_ols(data: pd.DataFrame, formula: str) -> dict[str, object]:
    model = smf.ols(formula, data=data).fit(cov_type="HC3")
    return {
        "method": "OLS-HC3",
        "n": int(model.nobs),
        "r2": float(model.rsquared),
        "coefficients": {k: float(v) for k, v in model.params.items()},
        "standard_errors": {k: float(v) for k, v in model.bse.items()},
        "p_values": {k: float(v) for k, v in model.pvalues.items()},
        "confidence_intervals": {
            k: (float(v[0]), float(v[1])) for k, v in model.conf_int().iterrows()
        },
    }


def logistic_regression(data: pd.DataFrame, formula: str) -> dict[str, object]:
    model = smf.glm(formula, data=data, family=sm.families.Binomial()).fit()
    return {
        "method": "logistic_glm",
        "n": int(model.nobs),
        "coefficients": {k: float(v) for k, v in model.params.items()},
        "odds_ratios": {k: float(np.exp(v)) for k, v in model.params.items()},
        "p_values": {k: float(v) for k, v in model.pvalues.items()},
        "deviance": float(model.deviance),
    }


def mixed_effects(data: pd.DataFrame, formula: str, group: str) -> dict[str, object]:
    result = smf.mixedlm(formula, data, groups=data[group]).fit(reml=True, method="lbfgs")
    return {
        "method": "linear_mixed_effects",
        "n": int(result.nobs),
        "fixed_effects": {k: float(v) for k, v in result.fe_params.items()},
        "random_effect_variance": float(result.cov_re.iloc[0, 0]),
        "converged": bool(result.converged),
    }


def permutation_mean_test(
    a: Iterable[float], b: Iterable[float], *, n_resamples: int = 5000, seed: int = 0
) -> TestResult:
    aa, bb = np.asarray(list(a), float), np.asarray(list(b), float)
    observed = float(aa.mean() - bb.mean())
    combined = np.concatenate([aa, bb])
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_resamples):
        perm = rng.permutation(combined)
        delta = float(perm[: len(aa)].mean() - perm[len(aa) :].mean())
        extreme += abs(delta) >= abs(observed)
    p = (extreme + 1) / (n_resamples + 1)
    return TestResult(
        "permutation_mean",
        observed,
        float(p),
        observed,
        None,
        {"n_resamples": float(n_resamples), "seed": float(seed)},
    )
