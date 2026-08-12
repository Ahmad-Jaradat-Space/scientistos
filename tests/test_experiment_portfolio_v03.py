from scientistos.modules.experiment_portfolio import (
    ExperimentCandidate,
    select_portfolio,
    should_stop_discovery,
)


def test_portfolio_prefers_falsifiable_high_gain_and_prunes_dominated():
    c = [
        ExperimentCandidate("a", 1, 1, 1, 1),
        ExperimentCandidate("b", 0.5, 2, 0.8, 0.4),
        ExperimentCandidate("c", 0.8, 1, 0.9, 0.8),
    ]
    d = select_portfolio(c, 2, max_experiments=2)
    assert "a" in [x.id for x in d.selected]
    assert "b" in d.rejected


def test_stopping_rule():
    assert should_stop_discovery(
        best_information_gain=0.001, repeated_null_rounds=0, budget_remaining_fraction=1
    )
