from scientistos.evals.contracts import (
    BenchmarkMeasurement,
    BenchmarkRunConfig,
    aggregate_measurements,
)


def test_run_id_is_deterministic_and_aggregates_replicates():
    cfg = BenchmarkRunConfig("x", "m", "abc", 1, seed=7)
    assert cfg.run_id == BenchmarkRunConfig("x", "m", "abc", 1, seed=7).run_id
    rows = [
        BenchmarkMeasurement("1", "x", "acc", 0.5, "m", "abc", 1),
        BenchmarkMeasurement("2", "x", "acc", 0.7, "m", "abc", 2),
    ]
    agg = aggregate_measurements(rows)
    assert agg.n == 2
    assert abs(agg.mean - 0.6) < 1e-9
    assert agg.std > 0
