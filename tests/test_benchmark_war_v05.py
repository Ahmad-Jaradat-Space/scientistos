import tempfile
from pathlib import Path

from scientistos.evals.benchmark_war import (
    BenchmarkCommand,
    BudgetSpec,
    LocalBenchmarkRunner,
    matched_run_pair,
    score_artifact_to_record,
)


def test_local_runner_records_hashes_and_score_artifact():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "run.py").write_text(
            "import json; json.dump({'scores':[1,2,3]},open('results.json','w')); import pathlib; pathlib.Path('artifacts').mkdir()"
        )
        spec = BenchmarkCommand(
            "toy", "experiment_search", ("python", "run.py"), artifacts_dir="artifacts"
        )
        budget = BudgetSpec("same", max_wall_seconds=10, max_cost_usd=1)
        m = LocalBenchmarkRunner().run(
            spec,
            workspace=root,
            scaffold="scientistos",
            budget=budget,
            tool_access=["python"],
            data_snapshot="abc",
            seed=1,
        )
        assert m.return_code == 0 and m.results_sha256
        r = score_artifact_to_record(m)
        assert r.scores == (1.0, 2.0, 3.0)


def test_matched_run_pair_detects_budget_mismatch():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "run.py").write_text(
            "import json; json.dump({'scores':[1,2,3]},open('results.json','w')); import pathlib; pathlib.Path('artifacts').mkdir()"
        )
        spec = BenchmarkCommand(
            "toy", "experiment_search", ("python", "run.py"), artifacts_dir="artifacts"
        )
        a = LocalBenchmarkRunner().run(
            spec,
            workspace=root,
            scaffold="scientistos",
            budget=BudgetSpec("same", max_wall_seconds=10),
            tool_access=["python"],
            data_snapshot="x",
            seed=1,
        )
        b = LocalBenchmarkRunner().run(
            spec,
            workspace=root,
            scaffold="baseline",
            budget=BudgetSpec("same", max_wall_seconds=20),
            tool_access=["python"],
            data_snapshot="x",
            seed=1,
        )
        ok, issues = matched_run_pair(a, b)
        assert not ok and any("wall" in x for x in issues)


def test_score_record_uses_immutable_results_snapshot_not_overwritten_workspace_file():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "run.py").write_text(
            "import json,os; json.dump({'scores':[float(os.environ.get('SCORE','1'))]*3},open('results.json','w')); import pathlib; pathlib.Path('artifacts').mkdir(exist_ok=True)"
        )
        spec = BenchmarkCommand(
            "toy",
            "experiment_search",
            ("python", "run.py"),
            artifacts_dir="artifacts",
            environment_allowlist=("SCORE",),
        )
        budget = BudgetSpec("same", max_wall_seconds=10)
        import os

        os.environ["SCORE"] = "7"
        a = LocalBenchmarkRunner().run(
            spec,
            workspace=root,
            scaffold="scientistos",
            budget=budget,
            tool_access=["python"],
            data_snapshot="x",
            seed=1,
        )
        os.environ["SCORE"] = "2"
        LocalBenchmarkRunner().run(
            spec,
            workspace=root,
            scaffold="baseline",
            budget=budget,
            tool_access=["python"],
            data_snapshot="x",
            seed=1,
        )
        r = score_artifact_to_record(a)
        assert r.scores == (7.0, 7.0, 7.0)
