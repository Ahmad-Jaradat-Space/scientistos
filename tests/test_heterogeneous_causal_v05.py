import numpy as np

from scientistos.modules.heterogeneous_causal_v05 import orthogonal_cate_forest


def test_orthogonal_forest_recovers_average_and_heterogeneous_signal():
    rng = np.random.default_rng(2)
    n = 300
    x = rng.normal(size=(n, 2))
    p = 1 / (1 + np.exp(-0.3 * x[:, 0]))
    t = rng.binomial(1, p)
    tau = 1 + 1.2 * (x[:, 1] > 0)
    y = 0.5 * x[:, 0] + tau * t + rng.normal(scale=0.3, size=n)
    out = orthogonal_cate_forest(y, t, x, n_estimators=120, seed=2)
    assert 1.2 < out.ate < 2.1
    assert out.cate[x[:, 1] > 0].mean() > out.cate[x[:, 1] <= 0].mean() + 0.3
