from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .parity import ExternalBenchmarkRecord
from .victory import mission_complete, mission_status


@dataclass(frozen=True)
class BudgetSpec:
    model: str
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    max_wall_seconds: float | None = None
    max_tool_calls: int | None = None
    compute_description: str = ""


@dataclass(frozen=True)
class BenchmarkRunManifest:
    benchmark: str
    capability: str
    scaffold: str
    budget: BudgetSpec
    tool_access: tuple[str, ...]
    data_snapshot: str
    seed: int
    command: tuple[str, ...]
    workspace: str
    started_at: float
    finished_at: float
    return_code: int
    stdout_sha256: str
    stderr_sha256: str
    results_sha256: str | None
    results_snapshot: str | None
    raw_artifacts_dir: str | None


@dataclass(frozen=True)
class BenchmarkCommand:
    benchmark: str
    capability: str
    command: tuple[str, ...]
    results_file: str = "results.json"
    artifacts_dir: str | None = None
    environment_allowlist: tuple[str, ...] = ()


class LocalBenchmarkRunner:
    """Run an already-installed external benchmark with reproducible manifests.

    ScientistOS deliberately does not auto-clone arbitrary repositories or install code from the
    internet. The caller supplies an audited local benchmark workspace and explicit command.
    """

    def run(
        self,
        spec: BenchmarkCommand,
        *,
        workspace: str | Path,
        scaffold: str,
        budget: BudgetSpec,
        tool_access: Sequence[str],
        data_snapshot: str,
        seed: int,
    ) -> BenchmarkRunManifest:
        root = Path(workspace).resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": str(seed)}
        for name in spec.environment_allowlist:
            if name in os.environ:
                env[name] = os.environ[name]
        start = time.time()
        proc = subprocess.run(
            spec.command,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=budget.max_wall_seconds,
            check=False,
        )
        end = time.time()
        stdout_path = root / f"scientistos-{spec.benchmark}-{scaffold}-stdout.txt"
        stderr_path = root / f"scientistos-{spec.benchmark}-{scaffold}-stderr.txt"
        stdout_path.write_text(proc.stdout, encoding="utf-8")
        stderr_path.write_text(proc.stderr, encoding="utf-8")
        result_path = root / spec.results_file
        result_sha = _sha(result_path) if result_path.exists() else None
        result_snapshot = None
        if result_path.exists():
            snap = root / f"scientistos-{spec.benchmark}-{scaffold}-results.json"
            snap.write_bytes(result_path.read_bytes())
            result_snapshot = str(snap.resolve())
        artifact_path = None
        if spec.artifacts_dir and (root / spec.artifacts_dir).exists():
            source_artifacts = root / spec.artifacts_dir
            snap_artifacts = root / f"scientistos-{spec.benchmark}-{scaffold}-artifacts"
            if snap_artifacts.exists():
                shutil.rmtree(snap_artifacts)
            shutil.copytree(source_artifacts, snap_artifacts)
            artifact_path = str(snap_artifacts.resolve())
        manifest = BenchmarkRunManifest(
            spec.benchmark,
            spec.capability,
            scaffold,
            budget,
            tuple(tool_access),
            data_snapshot,
            seed,
            spec.command,
            str(root),
            start,
            end,
            proc.returncode,
            _sha(stdout_path),
            _sha(stderr_path),
            result_sha,
            result_snapshot,
            artifact_path,
        )
        (root / f"scientistos-{spec.benchmark}-{scaffold}-manifest.json").write_text(
            json.dumps(_manifest_dict(manifest), sort_keys=True, indent=2), encoding="utf-8"
        )
        return manifest


def matched_run_pair(
    a: BenchmarkRunManifest, b: BenchmarkRunManifest
) -> tuple[bool, tuple[str, ...]]:
    issues = []
    if a.benchmark != b.benchmark or a.capability != b.capability:
        issues.append("benchmark/capability mismatch")
    if a.budget.model != b.budget.model:
        issues.append("foundation model mismatch")
    for f in (
        "max_tokens",
        "max_cost_usd",
        "max_wall_seconds",
        "max_tool_calls",
        "compute_description",
    ):
        if getattr(a.budget, f) != getattr(b.budget, f):
            issues.append(f"budget mismatch: {f}")
    if set(a.tool_access) != set(b.tool_access):
        issues.append("tool access mismatch")
    if a.data_snapshot != b.data_snapshot:
        issues.append("data snapshot mismatch")
    if a.seed != b.seed:
        issues.append("seed mismatch")
    return not issues, tuple(issues)


def score_artifact_to_record(
    manifest: BenchmarkRunManifest, *, blind_adjudication: bool = False
) -> ExternalBenchmarkRecord:
    path = (
        Path(manifest.results_snapshot)
        if manifest.results_snapshot
        else Path(manifest.workspace) / "results.json"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    p = json.loads(path.read_text(encoding="utf-8"))
    scores = p.get("scores")
    if not isinstance(scores, list) or len(scores) < 1:
        raise ValueError("results.json must contain scores list")
    return ExternalBenchmarkRecord(
        manifest.capability,
        manifest.benchmark,
        manifest.budget.model,
        manifest.scaffold,
        tuple(float(x) for x in scores),
        True,
        manifest.raw_artifacts_dir is not None,
        blind_adjudication,
        _comparison_fingerprint(manifest),
    )


def tournament_report(
    engineering: Mapping[str, bool], records: Sequence[ExternalBenchmarkRecord]
) -> dict[str, object]:
    cells = mission_status(engineering=engineering, records=records)
    return {
        "complete": mission_complete(cells),
        "cells": [
            {
                "capability": c.criterion.capability,
                "baseline": c.criterion.baseline,
                "state": c.state.value,
                "blockers": list(c.blockers),
                "comparisons": [
                    {
                        "benchmark": x.benchmark,
                        "n": x.n,
                        "treatment_mean": x.treatment_mean,
                        "control_mean": x.control_mean,
                        "delta": x.mean_delta,
                        "ci95": list(x.ci95),
                        "noninferior": x.noninferior,
                        "superior": x.superior,
                    }
                    for x in c.comparisons
                ],
            }
            for c in cells
        ],
    }


def load_benchmark_manifest(path: str | Path) -> BenchmarkRunManifest:
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    budget = BudgetSpec(**p["budget"])
    return BenchmarkRunManifest(
        benchmark=p["benchmark"],
        capability=p["capability"],
        scaffold=p["scaffold"],
        budget=budget,
        tool_access=tuple(p["tool_access"]),
        data_snapshot=p["data_snapshot"],
        seed=int(p["seed"]),
        command=tuple(p["command"]),
        workspace=p["workspace"],
        started_at=float(p["started_at"]),
        finished_at=float(p["finished_at"]),
        return_code=int(p["return_code"]),
        stdout_sha256=p["stdout_sha256"],
        stderr_sha256=p["stderr_sha256"],
        results_sha256=p.get("results_sha256"),
        results_snapshot=p.get("results_snapshot"),
        raw_artifacts_dir=p.get("raw_artifacts_dir"),
    )


def paired_records_from_manifests(
    scientistos_manifest: BenchmarkRunManifest,
    baseline_manifest: BenchmarkRunManifest,
    *,
    blind_adjudication: bool = False,
) -> tuple[ExternalBenchmarkRecord, ExternalBenchmarkRecord]:
    ok, issues = matched_run_pair(scientistos_manifest, baseline_manifest)
    if not ok:
        raise ValueError("unmatched benchmark runs: " + "; ".join(issues))
    if scientistos_manifest.scaffold.casefold() != "scientistos":
        raise ValueError("first manifest must be the ScientistOS treatment")
    a = score_artifact_to_record(scientistos_manifest, blind_adjudication=blind_adjudication)
    b = score_artifact_to_record(baseline_manifest, blind_adjudication=blind_adjudication)
    if a.comparison_fingerprint != b.comparison_fingerprint:
        raise RuntimeError("internal comparison fingerprint mismatch")
    return a, b


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_dict(m: BenchmarkRunManifest) -> dict[str, object]:
    return {
        **m.__dict__,
        "budget": m.budget.__dict__,
        "command": list(m.command),
        "tool_access": list(m.tool_access),
    }


def _comparison_fingerprint(m: BenchmarkRunManifest) -> str:
    payload = {
        "benchmark": m.benchmark,
        "capability": m.capability,
        "model": m.budget.model,
        "max_tokens": m.budget.max_tokens,
        "max_cost_usd": m.budget.max_cost_usd,
        "max_wall_seconds": m.budget.max_wall_seconds,
        "max_tool_calls": m.budget.max_tool_calls,
        "compute_description": m.budget.compute_description,
        "tool_access": sorted(m.tool_access),
        "data_snapshot": m.data_snapshot,
        "seed": m.seed,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
