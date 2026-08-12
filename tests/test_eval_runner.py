from pathlib import Path

from scientistos.evals.contracts import BenchmarkMeasurement, BenchmarkRunConfig
from scientistos.evals.runner import SandboxBenchmarkRunner, compare_paired_scaffolds
from scientistos.sandbox.base import ExecutionResult


class FakeSandbox:
    def run(self, command, workspace: Path, timeout_seconds=900):
        return ExecutionResult(
            tuple(command), 0, 'log\n{"score":0.8,"metric":"acc","task_count":10}', "", "fake"
        )


def test_benchmark_runner_and_paired_comparison(tmp_path):
    cfg = BenchmarkRunConfig("bench", "model", "abc", 1)
    out = SandboxBenchmarkRunner(FakeSandbox()).run(cfg, ["run"], tmp_path)
    assert out.measurement.score == 0.8
    t = [BenchmarkMeasurement("t", "bench", "acc", 0.8, "m", "s", 1)]
    c = [BenchmarkMeasurement("c", "bench", "acc", 0.6, "m", "base", 1)]
    comp = compare_paired_scaffolds(t, c)
    assert abs(comp.mean_delta - 0.2) < 1e-9
    assert comp.win_rate == 1.0
