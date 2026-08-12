from scientistos.modules.causal import (
    DAG,
    adjusted_ate,
    difference_in_differences,
    e_value,
    instrumental_variables_2sls,
    regression_discontinuity,
)


def test_dag_common_ancestor_candidate_adjustment():
    dag = DAG((("age", "treat"), ("age", "outcome"), ("treat", "outcome")))
    assert dag.plausible_backdoor_set("treat", "outcome") == ("age",)


def test_adjusted_ate_recovers_linear_treatment_effect():
    x = list(range(20))
    t = [i % 2 for i in x]
    y = [2 * ti + 0.1 * xi for ti, xi in zip(t, x, strict=True)]
    est = adjusted_ate(y, t, [[xi] for xi in x])
    assert abs(est.estimate - 2) < 1e-8


def test_did_recovers_effect():
    y = []
    tr = []
    post = []
    for t in (0, 1):
        for p in (0, 1):
            for i in range(8):
                tr.append(t)
                post.append(p)
                y.append(10 + t + 2 * p + 3 * t * p + i * 0.01)
    est = difference_in_differences(y, tr, post)
    assert abs(est.estimate - 3) < 1e-6


def test_iv_and_rd_and_evalue_execute():
    z = [i % 2 for i in range(40)]
    t = [0.8 * zz + (i % 3) * 0.05 for i, zz in enumerate(z)]
    y = [4 * tt + (i % 5) * 0.01 for i, tt in enumerate(t)]
    assert abs(instrumental_variables_2sls(y, t, z).estimate - 4) < 0.2
    r = [-1 + i * 0.05 for i in range(41)]
    yr = [2 * x + (5 if x >= 0 else 0) for x in r]
    assert abs(regression_discontinuity(yr, r, 0, 0.8).estimate - 5) < 1e-6
    assert e_value(2.0) > 2
