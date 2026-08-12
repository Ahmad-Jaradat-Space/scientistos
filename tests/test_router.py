from scientistos.providers.router import ModelRoute, ModelRouter, TaskClass


def test_cross_family_audit():
    a = ModelRoute("a", "fam-a", frozenset({TaskClass.ANALYSIS}))
    b = ModelRoute("b", "fam-b", frozenset({TaskClass.AUDIT}))
    assert ModelRouter.independent_judges(a, b)
