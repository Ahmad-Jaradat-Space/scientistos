from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .causal import CausalEstimate, instrumental_variables_2sls


@dataclass(frozen=True)
class GroupTimeATT:
    cohort: float
    time: float
    estimate: float
    standard_error: float
    treated_n: int
    control_n: int


@dataclass(frozen=True)
class StaggeredDIDResult:
    cells: tuple[GroupTimeATT, ...]
    aggregate_att: float
    aggregate_standard_error: float
    pretrend_cells: tuple[GroupTimeATT, ...]
    warnings: tuple[str, ...]


def panel_fixed_effects(
    data: pd.DataFrame,
    *,
    outcome: str,
    treatment: str,
    unit: str,
    time: str,
    controls: Sequence[str] = (),
) -> dict[str, object]:
    """Two-way fixed-effects regression with unit-clustered covariance.

    This is appropriate only when the TWFE estimand is scientifically justified. For staggered
    treatment adoption with heterogeneous effects, use ``staggered_group_time_did`` instead.
    """
    required = {outcome, treatment, unit, time, *controls}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    rhs = " + ".join([treatment, *controls, f"C({unit})", f"C({time})"])
    fit = smf.ols(f"{outcome} ~ {rhs}", data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data[unit]}
    )
    return {
        "method": "two_way_fixed_effects",
        "n": int(fit.nobs),
        "units": int(data[unit].nunique()),
        "periods": int(data[time].nunique()),
        "treatment_effect": float(fit.params[treatment]),
        "standard_error": float(fit.bse[treatment]),
        "p_value": float(fit.pvalues[treatment]),
        "assumptions": [
            "strict exogeneity conditional on fixed effects",
            "no problematic heterogeneous-treatment TWFE weighting",
            "cluster independence across units",
        ],
    }


def staggered_group_time_did(
    data: pd.DataFrame,
    *,
    outcome: str,
    unit: str,
    time: str,
    treatment_start: str,
    pre_periods: int = 2,
) -> StaggeredDIDResult:
    """Transparent group-time DiD using not-yet-treated/never-treated controls.

    For each adoption cohort g and evaluation time t, the comparison uses changes from g-1 to t.
    Controls are units untreated through t. This avoids forbidden already-treated comparisons that
    contaminate naive TWFE under heterogeneous effects. It is not a replacement for a full
    covariate-adjusted Callaway-Sant'Anna implementation, but exposes the same group-time estimand.
    """
    required = {outcome, unit, time, treatment_start}
    if not required.issubset(data.columns):
        raise ValueError("missing required panel columns")
    d = data[[outcome, unit, time, treatment_start]].copy()
    if d.duplicated([unit, time]).any():
        raise ValueError("one row per unit-time required")
    starts = d.groupby(unit)[treatment_start].first()
    cohorts = sorted(float(x) for x in starts.dropna().unique())
    cells: list[GroupTimeATT] = []
    pre: list[GroupTimeATT] = []
    warnings = []
    times = sorted(float(x) for x in d[time].unique())
    by = {(row[unit], float(row[time])): float(row[outcome]) for _, row in d.iterrows()}
    for g in cohorts:
        baseline = max((x for x in times if x < g), default=None)
        if baseline is None:
            warnings.append(f"cohort {g:g} has no pre-treatment baseline")
            continue
        treated_units = [u for u, s in starts.items() if pd.notna(s) and float(s) == g]
        for t in times:
            if t < g - pre_periods or t == baseline:
                continue
            control_units = [
                u for u, s in starts.items() if pd.isna(s) or float(s) > max(t, baseline)
            ]
            td = np.asarray(
                [
                    by[(u, t)] - by[(u, baseline)]
                    for u in treated_units
                    if (u, t) in by and (u, baseline) in by
                ],
                float,
            )
            cd = np.asarray(
                [
                    by[(u, t)] - by[(u, baseline)]
                    for u in control_units
                    if (u, t) in by and (u, baseline) in by
                ],
                float,
            )
            if len(td) < 2 or len(cd) < 2:
                continue
            est = float(td.mean() - cd.mean())
            se = float(np.sqrt(td.var(ddof=1) / len(td) + cd.var(ddof=1) / len(cd)))
            row = GroupTimeATT(g, t, est, se, len(td), len(cd))
            (cells if t >= g else pre).append(row)
    if not cells:
        raise ValueError("no estimable post-treatment group-time cells")
    weights = np.asarray([c.treated_n for c in cells], float)
    vals = np.asarray([c.estimate for c in cells], float)
    agg = float(np.average(vals, weights=weights))
    # Conservative independence approximation; reports cell estimates so users can use bootstrap externally.
    var = float(
        np.sum((weights / weights.sum()) ** 2 * np.asarray([c.standard_error**2 for c in cells]))
    )
    if any(abs(c.estimate) > 1.96 * c.standard_error for c in pre if c.standard_error > 0):
        warnings.append(
            "one or more pre-treatment placebo cells differ from zero at approximately 5%"
        )
    return StaggeredDIDResult(tuple(cells), agg, float(np.sqrt(var)), tuple(pre), tuple(warnings))


def quantile_regression(
    data: pd.DataFrame, formula: str, *, quantiles: Sequence[float] = (0.25, 0.5, 0.75)
) -> dict[str, object]:
    rows = {}
    for q in quantiles:
        if not 0 < q < 1:
            raise ValueError("quantiles must be in (0,1)")
        fit = smf.quantreg(formula, data=data).fit(q=float(q))
        rows[str(q)] = {
            "coefficients": {k: float(v) for k, v in fit.params.items()},
            "standard_errors": {k: float(v) for k, v in fit.bse.items()},
            "p_values": {k: float(v) for k, v in fit.pvalues.items()},
        }
    return {"method": "quantile_regression", "n": int(len(data)), "quantiles": rows}


def bartik_instrument(shares: Sequence[Sequence[float]], shocks: Sequence[float]) -> np.ndarray:
    s = np.asarray(shares, float)
    g = np.asarray(shocks, float)
    if s.ndim != 2 or s.shape[1] != len(g):
        raise ValueError("shares must be units x shocks")
    if np.any(s < 0):
        raise ValueError("shares must be non-negative")
    return s @ g


def bartik_iv_2sls(
    outcome: Iterable[float],
    treatment: Iterable[float],
    shares: Sequence[Sequence[float]],
    shocks: Sequence[float],
    covariates: Iterable[Iterable[float]] = (),
) -> CausalEstimate:
    z = bartik_instrument(shares, shocks)
    return instrumental_variables_2sls(outcome, treatment, z, covariates)


def bunching_excess_mass(
    running: Iterable[float],
    *,
    cutoff: float,
    bin_width: float,
    exclude_bins: int = 1,
    polynomial_degree: int = 3,
) -> dict[str, object]:
    """Estimate excess mass near a kink/notch against a smooth histogram counterfactual."""
    x = np.asarray(list(running), float)
    if len(x) < 50 or bin_width <= 0 or polynomial_degree < 1:
        raise ValueError("adequate data and positive bin width required")
    lo = np.floor((x.min() - cutoff) / bin_width) * bin_width + cutoff
    hi = np.ceil((x.max() - cutoff) / bin_width) * bin_width + cutoff
    edges = np.arange(lo, hi + bin_width * 1.01, bin_width)
    counts, edges = np.histogram(x, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    excluded = np.abs(centers - cutoff) <= exclude_bins * bin_width
    if np.sum(~excluded) <= polynomial_degree + 1:
        raise ValueError("not enough unaffected bins")
    coef = np.polyfit(centers[~excluded] - cutoff, counts[~excluded], polynomial_degree)
    expected = np.maximum(0, np.polyval(coef, centers - cutoff))
    observed_mass = float(counts[excluded].sum())
    expected_mass = float(expected[excluded].sum())
    excess = observed_mass - expected_mass
    return {
        "method": "bunching_excess_mass",
        "n": int(len(x)),
        "observed_mass": observed_mass,
        "counterfactual_mass": expected_mass,
        "excess_mass": float(excess),
        "relative_excess": float(excess / expected_mass) if expected_mass > 0 else None,
        "assumptions": [
            "counterfactual density smooth outside excluded region",
            "binning/polynomial choices pre-specified or sensitivity-tested",
            "no unrelated discontinuous density shock at cutoff",
        ],
    }


def fuzzy_rd_2sls(
    outcome: Iterable[float],
    treatment: Iterable[float],
    running: Iterable[float],
    *,
    cutoff: float,
    bandwidth: float,
) -> CausalEstimate:
    y = np.asarray(list(outcome), float)
    d = np.asarray(list(treatment), float)
    r = np.asarray(list(running), float)
    if not (len(y) == len(d) == len(r)):
        raise ValueError("aligned arrays required")
    keep = np.abs(r - cutoff) <= bandwidth
    if keep.sum() < 20:
        raise ValueError("insufficient observations inside RD bandwidth")
    z = (r[keep] >= cutoff).astype(float)
    centered = (r[keep] - cutoff)[:, None]
    out = instrumental_variables_2sls(y[keep], d[keep], z, centered)
    return CausalEstimate(
        "fuzzy RD local average treatment effect",
        out.estimate,
        out.standard_error,
        (
            "continuity of potential outcomes at cutoff",
            "no precise manipulation",
            "exclusion of threshold assignment except through treatment",
            "monotonicity",
        ),
        {**out.diagnostics, "bandwidth": float(bandwidth), "n": float(keep.sum())},
    )
