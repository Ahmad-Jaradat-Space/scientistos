import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from scientistos.modules.statistics_depth_v06 import *


def test_survival_and_multiple_testing():
    km = kaplan_meier([1, 2, 3, 4], [1, 1, 0, 1])
    assert km.survival[-1] >= 0
    lr = logrank_test([1, 2, 3, 4, 2, 4], [1, 1, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1])
    assert 0 <= lr["p_value"] <= 1
    assert len(holm_bonferroni([0.01, 0.03, 0.5])) == 3
    assert rubins_rules([1, 1.2, 1.1], [0.1, 0.1, 0.1])["standard_error"] > 0


def test_factor_calibration_nested_cv():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 4))
    fa = factor_analysis(x, factors=2)
    assert len(fa["loadings"]) == 4
    c = calibration_metrics([0, 1, 1, 0], [0.1, 0.8, 0.7, 0.2])
    assert c["brier"] < 0.2
    y = x[:, 0] + rng.normal(scale=0.1, size=50)
    out = nested_cv_score(lambda: Ridge(alpha=1), x, y, outer_folds=5)
    assert out["mean_rmse"] > 0


def test_multinomial_and_ordinal():
    rng = np.random.default_rng(3)
    n = 80
    x = rng.normal(size=n)
    latent = 0.7 * x + rng.normal(scale=1.2, size=n)
    cls = np.where(latent > 0.7, "c", np.where(latent < -0.7, "a", "b"))
    df = pd.DataFrame({"y": cls, "x": x})
    m = multinomial_logit(df, "y", ["x"])
    assert m["n"] == n
    o = ordinal_logit(df, "y", ["x"])
    assert o["n"] == n
