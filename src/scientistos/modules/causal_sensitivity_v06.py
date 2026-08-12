from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.stats as st
import statsmodels.api as sm


@dataclass(frozen=True)
class SensitivityCurvePoint:
    parameter: float
    estimate: float
    lower: float | None = None
    upper: float | None = None


def rosenbaum_matched_pair_bounds(
    differences: Sequence[float], gammas: Sequence[float] = (1, 1.25, 1.5, 2, 3)
) -> tuple[dict[str, float], ...]:
    """Rosenbaum-style sensitivity bounds for a matched-pair sign test.

    For each Γ, treatment odds within a pair may differ by up to Γ. This gives conservative
    binomial tail bounds for the number of positive nonzero pair differences.
    """
    d = np.asarray(differences, float)
    d = d[d != 0]
    n = len(d)
    if n < 1:
        raise ValueError("at least one nonzero matched-pair difference required")
    s = int(np.sum(d > 0))
    out = []
    for gamma in gammas:
        if gamma < 1:
            raise ValueError("Gamma must be >=1")
        plo = 1 / (1 + gamma)
        phi = gamma / (1 + gamma)
        # upper p is worst case for observing >=s positives; lower p is best case.
        upper = float(st.binom.sf(s - 1, n, phi))
        lower = float(st.binom.sf(s - 1, n, plo))
        out.append(
            {
                "gamma": float(gamma),
                "pairs": float(n),
                "positive_pairs": float(s),
                "p_lower": min(lower, upper),
                "p_upper": max(lower, upper),
            }
        )
    return tuple(out)


def simex_linear_measurement_error(
    outcome: Sequence[float],
    exposure: Sequence[float],
    *,
    error_sd: float,
    lambdas: Sequence[float] = (0.5, 1, 1.5, 2),
    simulations: int = 50,
    seed: int = 0,
) -> dict[str, object]:
    """SIMEX correction for classical additive measurement error in one linear exposure."""
    y = np.asarray(outcome, float)
    x = np.asarray(exposure, float)
    if len(y) != len(x) or len(y) < 20 or error_sd <= 0 or simulations < 10:
        raise ValueError("aligned n>=20, positive error_sd, simulations>=10")
    rng = np.random.default_rng(seed)
    rows = []
    for lam in lambdas:
        bs = []
        for _ in range(simulations):
            xx = x + rng.normal(scale=error_sd * math.sqrt(lam), size=len(x))
            bs.append(float(sm.OLS(y, sm.add_constant(xx)).fit().params[1]))
        rows.append((float(lam), float(np.mean(bs))))
    # quadratic extrapolation to lambda=-1 removes the declared error variance.
    coef = np.polyfit([r[0] for r in rows], [r[1] for r in rows], 2)
    corrected = float(np.polyval(coef, -1.0))
    naive = float(sm.OLS(y, sm.add_constant(x)).fit().params[1])
    return {
        "method": "SIMEX_linear",
        "naive": naive,
        "corrected": corrected,
        "curve": [{"lambda": a, "coefficient": b} for a, b in rows],
        "error_sd": float(error_sd),
        "assumptions": (
            "classical additive nondifferential measurement error",
            "declared measurement-error SD",
        ),
    }


def selection_bias_grid(
    observed_risk_treated: float,
    observed_risk_control: float,
    *,
    selection_rr_exposure: Sequence[float] = (1, 1.5, 2, 3),
    selection_rr_outcome: Sequence[float] = (1, 1.5, 2, 3),
) -> tuple[dict[str, float], ...]:
    """Simple bias-factor grid for unmeasured selection affecting exposure and outcome.

    Uses the standard confounding/selection bias factor (RR_EU*RR_UY)/(RR_EU+RR_UY-1) as a
    transparent stress test, not a point-identification correction.
    """
    if not (0 < observed_risk_treated <= 1 and 0 < observed_risk_control <= 1):
        raise ValueError("risks in (0,1]")
    rr = observed_risk_treated / observed_risk_control
    out = []
    for a in selection_rr_exposure:
        for b in selection_rr_outcome:
            if a < 1 or b < 1:
                raise ValueError("sensitivity RRs must be >=1")
            bf = (a * b) / (a + b - 1)
            out.append(
                {
                    "rr_exposure_selection": float(a),
                    "rr_outcome_selection": float(b),
                    "bias_factor": float(bf),
                    "adjusted_rr": float(rr / bf),
                }
            )
    return tuple(out)


def overlap_diagnostics(
    propensity: Sequence[float],
    treatment: Sequence[int],
    *,
    trim: tuple[float, float] = (0.05, 0.95),
) -> dict[str, float]:
    p = np.asarray(propensity, float)
    t = np.asarray(treatment, int)
    if len(p) != len(t) or np.any((p <= 0) | (p >= 1)) or not set(np.unique(t)).issubset({0, 1}):
        raise ValueError("aligned valid propensity/treatment required")
    lo, hi = trim
    keep = (p >= lo) & (p <= hi)
    weights = np.where(t == 1, 1 / p, 1 / (1 - p))
    ess = (weights.sum() ** 2) / np.sum(weights**2)
    return {
        "min_propensity": float(p.min()),
        "max_propensity": float(p.max()),
        "trimmed_fraction": float(1 - keep.mean()),
        "ipw_effective_sample_size": float(ess),
        "max_weight": float(weights.max()),
    }


def negative_control_battery(
    *,
    treatment_negative_control_p: float | None = None,
    outcome_negative_control_p: float | None = None,
    placebo_time_p: float | None = None,
    alpha: float = 0.05,
) -> dict[str, object]:
    vals = {
        "negative_control_treatment": treatment_negative_control_p,
        "negative_control_outcome": outcome_negative_control_p,
        "placebo_time": placebo_time_p,
    }
    failed = tuple(k for k, v in vals.items() if v is not None and v < alpha)
    missing = tuple(k for k, v in vals.items() if v is None)
    return {
        "passed": not failed,
        "failed": failed,
        "missing": missing,
        "alpha": float(alpha),
        "interpretation": "a significant negative-control/placebo association is evidence against the identification assumptions, not proof of a specific bias mechanism",
    }
