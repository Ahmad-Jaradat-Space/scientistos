import numpy as np
import pandas as pd

from scientistos.modules.advanced_stats_v04 import (
    bayesian_linear_regression,
    gee_gaussian,
    holt_winters_forecast,
    morans_i,
    multiple_imputation_mean,
    negative_binomial_glm,
    robust_regression,
    spectral_density,
)


def test_bayesian_robust_counts():
    rng = np.random.default_rng(3)
    n = 100
    x = rng.normal(size=n)
    y = 1 + 2 * x + rng.normal(size=n)
    b = bayesian_linear_regression(y, x)
    assert abs(b.posterior_mean[1] - 2) < 0.3
    df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "count": rng.negative_binomial(3, 0.5, size=n),
            "g": np.repeat(np.arange(20), 5),
        }
    )
    assert "x" in robust_regression(df, "y~x")["coefficients"]
    assert "x" in negative_binomial_glm(df, "count~x")["coefficients"]
    assert "x" in gee_gaussian(df, "y~x", "g")["coefficients"]


def test_time_signal_spatial_missing():
    rng = np.random.default_rng(1)
    s = np.sin(2 * np.pi * 0.1 * np.arange(100)) + rng.normal(scale=0.1, size=100)
    assert abs(spectral_density(s)["peak_frequency"] - 0.1) < 0.02
    assert len(holt_winters_forecast(s, steps=2)["forecast"]) == 2
    assert morans_i([1, 1, 3, 3], [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]) > 0
    df = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0, 5.0]})
    assert multiple_imputation_mean(df, "x", m=4)["estimate"] > 0
