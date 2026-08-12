import numpy as np

from scientistos.modules.causal_v04 import (
    CausalGraph,
    crossfit_dml_ate,
    ipw_ate,
    synthetic_control,
    tmle_binary_ate,
)


def test_dsep_and_backdoor():
    g = CausalGraph((("Z", "T"), ("Z", "Y"), ("T", "Y")))
    assert not g.d_separated("T", "Y", ())
    assert ("Z",) in g.backdoor_adjustment_sets("T", "Y")


def test_dml_ipw_recover_effect():
    rng = np.random.default_rng(4)
    n = 500
    x = rng.normal(size=(n, 2))
    p = 1 / (1 + np.exp(-x[:, 0]))
    t = (rng.random(n) < p).astype(int)
    y = 2 * t + x[:, 0] + rng.normal(scale=0.5, size=n)
    assert abs(ipw_ate(y, t, x).estimate - 2) < 0.3
    assert abs(crossfit_dml_ate(y, t, x, folds=3).estimate - 2) < 0.3


def test_tmle_and_synth():
    rng = np.random.default_rng(2)
    n = 600
    x = rng.normal(size=(n, 1))
    t = (rng.random(n) < 0.5).astype(int)
    pr = 1 / (1 + np.exp(-(-0.5 + 1.2 * t + 0.2 * x[:, 0])))
    y = (rng.random(n) < pr).astype(int)
    assert tmle_binary_ate(y, t, x).estimate > 0
    pre_c = np.column_stack([np.arange(5), np.arange(5) * 2])
    pre_t = 0.3 * pre_c[:, 0] + 0.7 * pre_c[:, 1]
    post_c = np.column_stack([np.arange(5, 8), np.arange(5, 8) * 2])
    post_t = 0.3 * post_c[:, 0] + 0.7 * post_c[:, 1] + 3
    assert abs(synthetic_control(pre_t, pre_c, post_t, post_c).estimate - 3) < 0.1
