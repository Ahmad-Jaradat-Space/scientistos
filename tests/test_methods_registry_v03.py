from scientistos.modules.methods_registry import METHODS, MethodFamily, recommend_methods


def test_methods_registry_has_breadth():
    assert len(METHODS) >= 18
    families = {m.family for m in METHODS.values()}
    assert (
        MethodFamily.CAUSAL in families
        and MethodFamily.BAYESIAN in families
        and MethodFamily.TIME_SERIES in families
        and MethodFamily.SURVIVAL in families
    )


def test_recommend_causal_longitudinal():
    names = [m.name for m in recommend_methods(causal=True, longitudinal=True, grouped=True)]
    assert "difference_in_differences" in names and "hierarchical_model" in names
