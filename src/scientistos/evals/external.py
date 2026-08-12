from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .parity import ExternalBenchmarkRecord


@dataclass(frozen=True)
class ExternalAdapter:
    benchmark: str
    capability: str
    required_paths: tuple[str, ...]
    score_file: str
    score_key: str = "score"

    def validate_workspace(self, root: str | Path) -> tuple[bool, tuple[str, ...]]:
        r = Path(root)
        missing = tuple(p for p in self.required_paths if not (r / p).exists())
        return not missing, missing

    def ingest_scores(
        self,
        root: str | Path,
        *,
        model: str,
        scaffold: str,
        matched_budget: bool = True,
        raw_artifacts_retained: bool = True,
        blind_adjudication: bool = False,
        comparison_fingerprint: str | None = None,
    ) -> ExternalBenchmarkRecord:
        r = Path(root)
        ok, missing = self.validate_workspace(r)
        if not ok:
            raise FileNotFoundError("missing benchmark paths: " + ", ".join(missing))
        payload = json.loads((r / self.score_file).read_text(encoding="utf-8"))
        scores = payload.get("scores")
        if scores is None and self.score_key in payload:
            scores = [payload[self.score_key]]
        if not isinstance(scores, list):
            raise ValueError("score file must contain scores list or score key")
        return ExternalBenchmarkRecord(
            self.capability,
            self.benchmark,
            model,
            scaffold,
            tuple(float(x) for x in scores),
            matched_budget,
            raw_artifacts_retained,
            blind_adjudication,
            comparison_fingerprint,
        )


ADAPTERS: Mapping[str, ExternalAdapter] = {
    "causalgame": ExternalAdapter(
        "causalgame", "causal_inference", ("results.json",), "results.json"
    ),
    "chart_mrag": ExternalAdapter(
        "chart_mrag", "multimodal_rag", ("results.json",), "results.json"
    ),
    "unidoc_bench": ExternalAdapter(
        "unidoc_bench", "multimodal_rag", ("results.json",), "results.json"
    ),
    "autoresearchbench": ExternalAdapter(
        "autoresearchbench", "literature_retrieval", ("results.json",), "results.json"
    ),
    "paperwritingbench": ExternalAdapter(
        "paperwritingbench", "manuscript_generation", ("results.json",), "results.json"
    ),
    "reviewbench": ExternalAdapter("reviewbench", "peer_review", ("results.json",), "results.json"),
    "paperbanana_bench": ExternalAdapter(
        "paperbanana_bench", "figure_generation", ("results.json",), "results.json"
    ),
    "researchgym": ExternalAdapter(
        "researchgym", "experiment_search", ("results.json",), "results.json"
    ),
    "researchclawbench": ExternalAdapter(
        "researchclawbench", "autonomous_discovery", ("results.json",), "results.json"
    ),
    "airs_bench": ExternalAdapter(
        "airs_bench", "experiment_search", ("results.json",), "results.json"
    ),
    "astabench_literature": ExternalAdapter(
        "astabench_literature", "literature_retrieval", ("results.json",), "results.json"
    ),
    "papermind": ExternalAdapter("papermind", "multimodal_rag", ("results.json",), "results.json"),
    "astabench_analysis": ExternalAdapter(
        "astabench_analysis", "statistical_breadth", ("results.json",), "results.json"
    ),
    "seeded_statistics": ExternalAdapter(
        "seeded_statistics", "statistical_breadth", ("results.json",), "results.json"
    ),
    "seeded_causal": ExternalAdapter(
        "seeded_causal", "causal_inference", ("results.json",), "results.json"
    ),
    "fepbench": ExternalAdapter("fepbench", "figure_generation", ("results.json",), "results.json"),
    "sciagentarena": ExternalAdapter(
        "sciagentarena", "autonomous_discovery", ("results.json",), "results.json"
    ),
}
