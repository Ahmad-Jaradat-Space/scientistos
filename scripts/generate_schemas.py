from __future__ import annotations

import json
from pathlib import Path

from scientistos.models import (
    ClaimRecord,
    EvidenceRecord,
    ExperimentSpec,
    FigureSpec,
    ReproductionRecord,
    ResultRecord,
    RunManifest,
    SourceRecord,
)

MODELS = {
    "source": SourceRecord,
    "evidence": EvidenceRecord,
    "claim": ClaimRecord,
    "experiment": ExperimentSpec,
    "run_manifest": RunManifest,
    "result": ResultRecord,
    "reproduction": ReproductionRecord,
    "figure": FigureSpec,
}


def main() -> None:
    target = Path("schemas")
    target.mkdir(parents=True, exist_ok=True)
    for name, model in MODELS.items():
        path = target / f"{name}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n")
        print(path)


if __name__ == "__main__":
    main()
