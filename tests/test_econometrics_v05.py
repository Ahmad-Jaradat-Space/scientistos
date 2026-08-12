import numpy as np
import pandas as pd

from scientistos.modules.econometrics_v05 import (
    bartik_instrument,
    bunching_excess_mass,
    fuzzy_rd_2sls,
    panel_fixed_effects,
    quantile_regression,
    staggered_group_time_did,
)


def test_panel_fe_recovers_positive_effect():
    rows = []
    for u in range(12):
        for t in range(5):
            tr = 1 if (u < 6 and t >= 3) else 0
            rows.append((u, t, tr, 0.4 * u + 0.2 * t + 2 * tr))
    d = pd.DataFrame(rows, columns=["u", "t", "tr", "y"])
    out = panel_fixed_effects(d, outcome="y", treatment="tr", unit="u", time="t")
    assert abs(out["treatment_effect"] - 2) < 1e-6


def test_staggered_group_time_did_avoids_already_treated_controls():
    rows = []
    for u in range(20):
        g = 3 if u < 8 else (4 if u < 14 else np.nan)
        for t in range(6):
            y = u * 0.05 + t * 0.1 + (2 if np.isfinite(g) and t >= g else 0)
            rows.append((u, t, g, y))
    d = pd.DataFrame(rows, columns=["u", "t", "g", "y"])
    out = staggered_group_time_did(d, outcome="y", unit="u", time="t", treatment_start="g")
    assert abs(out.aggregate_att - 2) < 1e-6


def test_quantile_and_bartik_and_bunching_and_fuzzy_rd():
    x = np.arange(100, dtype=float)
    d = pd.DataFrame({"x": x, "y": 1 + 2 * x})
    q = quantile_regression(d, "y ~ x", quantiles=(0.5,))
    assert abs(q["quantiles"]["0.5"]["coefficients"]["x"] - 2) < 1e-6
    z = bartik_instrument([[0.5, 0.5], [0.2, 0.8]], [1, 3])
    assert np.allclose(z, [2, 2.6])
    rng = np.random.default_rng(1)
    run = np.r_[rng.normal(-2, 1, 500), rng.normal(0, 0.1, 150), rng.normal(2, 1, 500)]
    b = bunching_excess_mass(run, cutoff=0, bin_width=0.2)
    assert b["excess_mass"] > 0
    r = np.linspace(-1, 1, 200)
    instr = (r >= 0).astype(float)
    treat = 0.1 * r + 0.8 * instr
    y = 3 * treat + 0.2 * r
    rd = fuzzy_rd_2sls(y, treat, r, cutoff=0, bandwidth=0.8)
    assert abs(rd.estimate - 3) < 0.2
