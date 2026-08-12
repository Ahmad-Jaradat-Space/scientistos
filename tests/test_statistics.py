from scientistos.modules.statistics import (
    AnalysisPlan,
    StatisticalTestSpec,
    benjamini_hochberg,
    bootstrap_ci,
    cohens_d,
    validate_analysis_plan,
)


def test_bh_and_effect_size_and_bootstrap_are_deterministic():
    assert benjamini_hochberg([0.001, 0.02, 0.2], 0.05) == [True, True, False]
    assert cohens_d([2, 3, 4], [1, 2, 3]) > 0
    assert bootstrap_ci([1, 2, 3, 4], n_resamples=200, seed=4) == bootstrap_ci(
        [1, 2, 3, 4], n_resamples=200, seed=4
    )


def test_analysis_plan_flags_underspecification():
    test = StatisticalTestSpec("t", "y", ("x",), "mean difference", "difference=0")
    plan = AnalysisPlan("p", (test,), missing_data_strategy="declare")
    issues = validate_analysis_plan(plan)
    assert any("missing-data" in x for x in issues)
    assert any("assumptions" in x for x in issues)
