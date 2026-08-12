import numpy as np
import pandas as pd

from scientistos.modules.statistical_v04 import (
    arima_forecast,
    cluster_robust_ols,
    contingency_test,
    cox_ph,
    one_way_anova,
    paired_t,
    poisson_glm,
    quantile_regression,
    random_effects_meta,
    required_two_sample_n,
)


def test_common_tests():
    assert paired_t([2.0, 3.1, 4.2, 5.0], [1.0, 2.2, 3.0, 4.1]).estimate > 0
    assert one_way_anova([1, 2, 1], [4, 5, 4]).p_value < 0.05
    assert contingency_test([[10, 0], [0, 10]]).p_value < 0.01


def test_models():
    rng = np.random.default_rng(1)
    n = 120
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x": x,
            "y": rng.poisson(np.exp(0.2 + 0.3 * x)),
            "q": 2 * x + rng.normal(size=n),
            "g": np.repeat(np.arange(12), 10),
        }
    )
    assert "x" in poisson_glm(df, "y~x")["coefficients"]
    assert abs(quantile_regression(df, "q~x")["coefficients"]["x"] - 2) < 0.5
    assert "x" in cluster_robust_ols(df, "q~x", "g")["coefficients"]


def test_survival_time_meta_power():
    rng = np.random.default_rng(8)
    t = rng.exponential(10, size=40) + 1
    e = rng.binomial(1, 0.75, size=40)
    x = rng.normal(size=(40, 1))
    assert cox_ph(t, e, x)["n"] == 40
    assert len(arima_forecast(np.random.default_rng(2).normal(size=40), steps=2)["forecast"]) == 2
    assert random_effects_meta([0.2, 0.3, 0.4], [0.01, 0.02, 0.015])["k"] == 3
    assert required_two_sample_n(0.5) > 20
