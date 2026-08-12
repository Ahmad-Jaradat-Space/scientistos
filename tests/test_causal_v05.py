import numpy as np

from scientistos.modules.causal_v04 import CausalGraph
from scientistos.modules.causal_v05 import (
    balance_stress_test,
    g_computation_ate,
    graph_is_acyclic,
    identify_causal_effect,
    intervention_discrimination_score,
    overlap_weighted_ate,
    positivity_stress_test,
    rank_discriminating_interventions,
    subgroup_dr_effects,
)


def test_identification_report_finds_backdoor_set():
    g = CausalGraph((("Z", "X"), ("Z", "Y"), ("X", "Y")))
    r = identify_causal_effect(g, "X", "Y")
    assert r.acyclic
    assert ("Z",) in r.minimal_adjustment_sets
    assert r.identifiable_by_observed_backdoor


def test_cycle_is_rejected_for_dag_identification():
    g = CausalGraph((("A", "B"), ("B", "A")))
    assert not graph_is_acyclic(g)
    assert not identify_causal_effect(g, "A", "B").acyclic


def test_estimators_recover_simple_effect():
    rng = np.random.default_rng(4)
    n = 500
    z = rng.normal(size=(n, 2))
    logits = 0.7 * z[:, 0] - 0.4 * z[:, 1]
    p = 1 / (1 + np.exp(-logits))
    t = (rng.random(n) < p).astype(int)
    y = 2 * t + 0.5 * z[:, 0] + rng.normal(scale=0.6, size=n)
    g = g_computation_ate(y, t, z)
    o = overlap_weighted_ate(y, t, z)
    assert abs(g.estimate - 2) < 0.25
    assert abs(o.estimate - 2) < 0.25
    assert 0 <= positivity_stress_test(t, z).value <= 1
    assert balance_stress_test(t, z).value is not None


def test_subgroup_dr_effects_returns_groups():
    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(size=(n, 1))
    t = (rng.random(n) < 0.5).astype(int)
    group = np.where(x[:, 0] > 0, "hi", "lo")
    y = t * (1 + (group == "hi")) + 0.2 * x[:, 0] + rng.normal(scale=0.5, size=n)
    out = subgroup_dr_effects(y, t, x, group)
    assert {"hi", "lo"} <= set(out)
    assert out["hi"].estimate > out["lo"].estimate


def test_intervention_ranking_prefers_graph_disagreement():
    g1 = CausalGraph((("X", "Y"), ("Z", "Y")))
    g2 = CausalGraph((("Z", "X"), ("X", "Y")))
    g3 = CausalGraph((("Z", "X"),))
    assert intervention_discrimination_score([g1, g2, g3], "X", "Y") > 0
    rows = rank_discriminating_interventions([g1, g2, g3], ["X", "Z"], "Y")
    assert rows[0][1] >= rows[1][1]
