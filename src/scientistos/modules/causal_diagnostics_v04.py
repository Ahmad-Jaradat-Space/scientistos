from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .causal import CausalEstimate
from .causal_v04 import crossfit_dml_ate


@dataclass(frozen=True)
class BalanceDiagnostic:
    standardized_mean_differences: tuple[float, ...]
    max_abs_smd: float
    acceptable: bool


def standardized_balance(
    treatment: Iterable[int],
    covariates: Sequence[Sequence[float]],
    weights: Iterable[float] | None = None,
    *,
    threshold: float = 0.1,
) -> BalanceDiagnostic:
    t = np.asarray(list(treatment), int)
    x = np.asarray(covariates, float)
    if x.ndim == 1:
        x = x[:, None]
    w = np.ones(len(t)) if weights is None else np.asarray(list(weights), float)
    smds = []
    for j in range(x.shape[1]):
        a = x[t == 1, j]
        b = x[t == 0, j]
        wa = w[t == 1]
        wb = w[t == 0]
        ma = np.average(a, weights=wa)
        mb = np.average(b, weights=wb)
        va = np.average((a - ma) ** 2, weights=wa)
        vb = np.average((b - mb) ** 2, weights=wb)
        sd = np.sqrt((va + vb) / 2)
        smds.append(float((ma - mb) / sd) if sd else 0.0)
    mx = max(map(abs, smds), default=0.0)
    return BalanceDiagnostic(tuple(smds), mx, mx <= threshold)


def negative_control_outcome_test(
    negative_outcome: Iterable[float],
    treatment: Iterable[int],
    covariates: Sequence[Sequence[float]],
) -> CausalEstimate:
    est = crossfit_dml_ate(negative_outcome, treatment, covariates, folds=2)
    return CausalEstimate(
        "negative-control outcome effect (target zero)",
        est.estimate,
        est.standard_error,
        est.assumptions,
        {**est.diagnostics, "negative_control": True},
    )


def mediation_product_method(
    treatment: Iterable[float],
    mediator: Iterable[float],
    outcome: Iterable[float],
    covariates: Sequence[Sequence[float]] = (),
) -> dict[str, object]:
    import statsmodels.api as sm

    t = np.asarray(list(treatment), float)
    m = np.asarray(list(mediator), float)
    y = np.asarray(list(outcome), float)
    c = np.asarray(list(covariates), float)
    if c.size and c.ndim == 1:
        c = c[:, None]
    X1 = sm.add_constant(np.column_stack([t, c]) if c.size else t[:, None], has_constant="add")
    a = sm.OLS(m, X1).fit()
    X2 = sm.add_constant(
        np.column_stack([t, m, c]) if c.size else np.column_stack([t, m]), has_constant="add"
    )
    b = sm.OLS(y, X2).fit()
    indirect = float(a.params[1] * b.params[2])
    direct = float(b.params[1])
    total = direct + indirect
    return {
        "method": "product_of_coefficients_mediation",
        "indirect_effect": indirect,
        "direct_effect": direct,
        "total_effect": total,
        "assumptions": (
            "sequential ignorability",
            "no treatment-induced mediator-outcome confounding",
            "linear models",
        ),
    }


def event_study(
    y: Iterable[float], treated: Iterable[int], relative_time: Iterable[int], *, reference: int = -1
) -> dict[str, object]:
    import statsmodels.api as sm

    yv = np.asarray(list(y), float)
    tv = np.asarray(list(treated), int)
    rt = np.asarray(list(relative_time), int)
    times = sorted(set(rt) - {reference})
    cols = []
    names = []
    for k in times:
        cols.append(((rt == k) & (tv == 1)).astype(float))
        names.append(k)
    X = sm.add_constant(np.column_stack(cols), has_constant="add")
    fit = sm.OLS(yv, X).fit(cov_type="HC3")
    return {
        "method": "event_study",
        "reference": reference,
        "effects": {int(k): float(fit.params[i + 1]) for i, k in enumerate(names)},
        "standard_errors": {int(k): float(fit.bse[i + 1]) for i, k in enumerate(names)},
        "pretrend_joint_proxy_p": float(
            max(fit.pvalues[i + 1] for i, k in enumerate(names) if k < 0)
        )
        if any(k < 0 for k in names)
        else None,
    }
