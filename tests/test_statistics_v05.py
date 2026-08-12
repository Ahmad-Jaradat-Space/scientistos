import numpy as np
import pandas as pd

from scientistos.modules.statistics_v05 import (
    bca_bootstrap_ci,
    benjamini_yekutieli,
    diagnostic_method_recommendations,
    friedman_test,
    holm_adjust,
    kaplan_meier,
    ols_diagnostics,
    wilcoxon_signed_rank,
)


def test_ols_diagnostics_and_recommendations():
    rng = np.random.default_rng(2)
    x = np.linspace(0, 5, 120)
    y = 2 * x + rng.normal(0, 0.5 + 0.3 * x, 120)
    data = pd.DataFrame({"y": y, "x": x})
    model, diag = ols_diagnostics(data, "y ~ x")
    assert model["r_squared"] > 0.8
    assert diag.n == 120
    assert isinstance(diagnostic_method_recommendations(diag), tuple)


def test_nonparametric_repeated_tests():
    a = [1, 2, 3, 4, 5]
    b = [1, 1, 2, 3, 3]
    c = [2, 3, 4, 5, 6]
    assert 0 <= wilcoxon_signed_rank(a, b)["p_value"] <= 1
    assert 0 <= friedman_test(a, b, c)["p_value"] <= 1


def test_kaplan_meier_monotone_survival():
    out = kaplan_meier([1, 2, 3, 4, 5], [1, 0, 1, 1, 0])
    surv = [row[3] for row in out["curve"]]
    assert all(
        a >= b for a, b in zip(surv, surv[1:], strict=False)
    )  # deliberately ragged pairwise scan


def test_multiple_testing_adjustments_are_valid():
    p = [0.001, 0.02, 0.04, 0.2]
    assert all(0 <= x <= 1 for x in holm_adjust(p))
    assert all(0 <= x <= 1 for x in benjamini_yekutieli(p))


def test_bca_contains_sample_mean_on_symmetric_data():
    x = np.arange(1, 21, dtype=float)
    lo, hi = bca_bootstrap_ci(x, reps=500, seed=3)
    assert lo < x.mean() < hi
