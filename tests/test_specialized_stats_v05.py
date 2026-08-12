import numpy as np
import pandas as pd

from scientistos.modules.specialized_stats_v05 import (
    bayesian_logistic_laplace,
    finite_mixture_regression,
    latent_class_binary,
    observed_path_model,
    partial_least_squares,
    principal_components,
    specification_curve,
    spline_additive_regression,
)


def test_latent_class_and_mixture_and_spec_curve():
    rng = np.random.default_rng(3)
    n = 200
    z = rng.binomial(1, 0.5, n)
    x = np.column_stack(
        [rng.binomial(1, 0.8 * z + 0.1 * (1 - z)), rng.binomial(1, 0.75 * z + 0.15 * (1 - z))]
    )
    lc = latent_class_binary(x, classes=2, seed=2)
    assert lc.bic > 0 and lc.posterior.shape == (n, 2)
    xx = rng.normal(size=(n, 1))
    group = rng.binomial(1, 0.5, n)
    y = (
        (1 + 2 * xx[:, 0]) * (1 - group)
        + (-1 + 0.5 * xx[:, 0]) * group
        + rng.normal(scale=0.2, size=n)
    )
    m = finite_mixture_regression(y, xx, components=2, seed=1)
    assert m.responsibilities.shape == (n, 2)
    d = pd.DataFrame(
        {
            "y": 1 + 2 * xx[:, 0] + rng.normal(scale=0.2, size=n),
            "x": xx[:, 0],
            "z": rng.normal(size=n),
        }
    )
    s = specification_curve(d, ["y ~ x", "y ~ x + z"], term="x")
    assert len(s["specifications"]) == 2 and s["median_estimate"] > 1.5


def test_bayesian_dimension_reduction_splines_and_path_model():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(120, 3))
    p = 1 / (1 + np.exp(-x[:, 0]))
    yb = rng.binomial(1, p)
    b = bayesian_logistic_laplace(yb, x)
    assert b["map"][1] > 0
    pca = principal_components(x, components=2)
    assert len(pca["components"]) == 2
    y = 2 * x[:, 0] - x[:, 1] + rng.normal(scale=0.2, size=120)
    pls = partial_least_squares(y, x, components=2)
    assert pls["rmse_in_sample"] < 1
    gam = spline_additive_regression(y, x[:, :2], knots=5)
    assert gam["basis_features"] > 2
    d = pd.DataFrame({"x": x[:, 0], "m": 0.5 * x[:, 0] + rng.normal(scale=0.2, size=120)})
    d["y"] = 0.4 * d.x + 0.8 * d.m + rng.normal(scale=0.2, size=120)
    path = observed_path_model(d, {"m": ["x"], "y": ["x", "m"]})
    assert path["equations"]["y"]["coefficients"]["m"] > 0.5
