from scientistos.evals.parity import ExternalBenchmarkRecord, ParityGate, capability_green


def test_green_requires_evidence():
    g = ParityGate("x", "b", "m", "higher", 10, min_replicates=3)
    good = ExternalBenchmarkRecord("x", "b", "m", "s", (11, 12, 11), True, True, True)
    bad = ExternalBenchmarkRecord("x", "b", "m", "s", (12,), True, True, True)
    assert capability_green(good, g) and not capability_green(bad, g)
