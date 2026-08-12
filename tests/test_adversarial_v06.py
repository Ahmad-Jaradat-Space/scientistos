from scientistos.evals.adversarial_v06 import *
from scientistos.evals.parity import ExternalBenchmarkRecord


def rec(scaffold, seed, scores):
    return ExternalBenchmarkRecord(
        "x", "b", "m", scaffold, tuple(scores), True, True, False, f"f{seed}"
    )


def test_robust_superiority():
    t = [rec("scientistos", i, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]) for i in range(2)]
    c = [rec("base", i, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) for i in range(2)]
    r = robust_paired_superiority(t, c, bootstrap_samples=300, min_pairs=2, min_total_tasks=20)
    assert r.superior
    assert holm_familywise([0.01, 0.03])[0] <= holm_familywise([0.01, 0.03])[1]
