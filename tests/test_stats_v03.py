from scientistos.modules.statistics import (
    hedges_g,
    inverse_variance_meta_analysis,
    mean_difference_ci,
    power_two_sample_t,
    required_n_two_sample_t,
)


def test_extended_statistics():
    assert hedges_g([1, 2, 3, 4], [0, 1, 2, 3]) > 0
    delta, lo, hi = mean_difference_ci([2, 3, 4, 5], [1, 2, 3, 4])
    assert delta == 1 and lo < delta < hi
    meta = inverse_variance_meta_analysis([0.2, 0.4, 0.3], [0.1, 0.2, 0.1])
    assert 0.2 < meta["effect"] < 0.4
    assert 0 < power_two_sample_t(0.5, 50) < 1
    assert required_n_two_sample_t(0.5) > 10
