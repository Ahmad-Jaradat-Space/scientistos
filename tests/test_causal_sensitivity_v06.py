import numpy as np

from scientistos.modules.causal_sensitivity_v06 import *


def test_rosenbaum_and_overlap():
    r = rosenbaum_matched_pair_bounds([1, 1, 1, -1, 1], [1, 2])
    assert r[1]["p_upper"] >= r[1]["p_lower"]
    d = overlap_diagnostics([0.1, 0.2, 0.8, 0.9], [0, 1, 0, 1])
    assert d["max_weight"] >= 1


def test_simex_and_selection():
    rng = np.random.default_rng(2)
    x = rng.normal(size=60)
    y = 2 * x + rng.normal(size=60)
    r = simex_linear_measurement_error(y, x, error_sd=0.2, simulations=10)
    assert "corrected" in r
    g = selection_bias_grid(0.2, 0.1)
    assert len(g) == 16
    assert negative_control_battery(treatment_negative_control_p=0.01)["passed"] is False
