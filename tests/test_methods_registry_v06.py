from scientistos.modules.methods_registry import METHODS


def test_v06_method_breadth_floor():
    assert len(METHODS) >= 80
    for name in [
        "tmle",
        "double_machine_learning",
        "staggered_group_time_did",
        "bartik_iv",
        "rosenbaum_bounds",
        "simex_measurement_error",
        "multinomial_logit",
        "ordinal_logit",
        "factor_analysis",
        "nested_cross_validation",
    ]:
        assert name in METHODS
