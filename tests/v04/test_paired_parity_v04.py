from scientistos.evals.parity import ExternalBenchmarkRecord, paired_parity


def test_paired_superiority():
    t = ExternalBenchmarkRecord("x", "b", "m", "s", (12, 13, 14, 15), True, True, True)
    c = ExternalBenchmarkRecord("x", "b", "m", "base", (10, 10, 11, 11), True, True, True)
    r = paired_parity(t, c)
    assert r.noninferior and r.superior and r.ci95[0] > 0
