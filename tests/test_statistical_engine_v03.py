import pandas as pd

from scientistos.modules.statistical_engine import (
    correlation_test,
    logistic_regression,
    mann_whitney,
    permutation_mean_test,
    robust_ols,
    welch_t_test,
)


def test_statistical_engine_common_methods():
    assert welch_t_test([2, 3, 4, 5], [1, 2, 3, 4]).effect == 1
    assert -1 <= mann_whitney([1, 2, 3], [3, 4, 5]).effect <= 1
    assert correlation_test([1, 2, 3, 4], [2, 4, 6, 8]).effect > 0.99
    df = pd.DataFrame({"y": [1, 2, 3, 4, 5, 6], "x": [0, 1, 2, 3, 4, 5]})
    assert robust_ols(df, "y ~ x")["coefficients"]["x"] > 0
    b = pd.DataFrame(
        {"y": [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0], "x": [0, 1, 2, 1, 3, 2, 4, 5, 3, 6, 4, 7]}
    )
    assert "odds_ratios" in logistic_regression(b, "y ~ x")
    assert 0 <= permutation_mean_test([1, 2, 3], [4, 5, 6], n_resamples=100).p_value <= 1
