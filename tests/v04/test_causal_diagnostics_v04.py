import numpy as np

from scientistos.modules.causal_diagnostics_v04 import (
    event_study,
    mediation_product_method,
    negative_control_outcome_test,
    standardized_balance,
)


def test_balance_negative_control_mediation():
    rng = np.random.default_rng(5)
    n = 200
    x = rng.normal(size=(n, 2))
    t = rng.binomial(1, 0.5, size=n)
    assert standardized_balance(t, x).max_abs_smd < 0.5
    neg = x[:, 0] + rng.normal(size=n)
    assert abs(negative_control_outcome_test(neg, t, x).estimate) < 0.5
    m = 0.8 * t + rng.normal(size=n)
    y = 0.5 * t + 1.2 * m + rng.normal(size=n)
    med = mediation_product_method(t, m, y)
    assert med["indirect_effect"] > 0


def test_event_study():
    rt = np.tile(np.arange(-2, 3), 20)
    tr = np.repeat([0, 1], 50)
    y = 0.2 * rt + tr * (rt >= 0) * 2 + np.random.default_rng(2).normal(scale=0.2, size=100)
    r = event_study(y, tr, rt)
    assert 0 in r["effects"]
