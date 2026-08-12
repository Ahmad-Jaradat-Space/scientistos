from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..providers.base import ModelProvider, VisionProvider


@dataclass(frozen=True)
class FigurePlan:
    figure_id: str
    kind: str
    purpose: str
    claim_ids: tuple[str, ...]
    variables: tuple[str, ...]
    uncertainty_required: bool
    panels: tuple[str, ...] = ()
    caption_requirements: tuple[str, ...] = ()
    semantic_atoms: tuple[str, ...] = ()


@dataclass(frozen=True)
class FigureAudit:
    data_fidelity: float
    semantic_fidelity: float
    readability: float
    accessibility: float
    publication_ready: bool
    issues: tuple[str, ...]


class ScientificFigurePlanner:
    """Select figure families from the scientific purpose before styling or rendering."""

    @staticmethod
    def plan(
        *,
        figure_id: str,
        purpose: str,
        claim_ids: Sequence[str],
        variables: Sequence[str],
        task: str,
        uncertainty_available: bool = True,
    ) -> FigurePlan:
        task = task.casefold().strip()
        mapping = {
            "relationship": "scatter_with_fit",
            "time_series": "line_with_interval",
            "group_comparison": "distribution_with_points",
            "effect_estimates": "forest",
            "classification": "calibration_and_roc",
            "model_diagnostics": "residual_diagnostics",
            "matrix": "heatmap",
            "paired": "paired_change",
        }
        kind = mapping.get(task, "scatter_with_fit")
        return FigurePlan(
            figure_id,
            kind,
            purpose,
            tuple(claim_ids),
            tuple(variables),
            uncertainty_available
            and kind in {"scatter_with_fit", "line_with_interval", "effect_estimates", "forest"},
            caption_requirements=(
                "sample size",
                "uncertainty definition",
                "analysis method",
                "primary result",
            ),
            semantic_atoms=(purpose, *claim_ids),
        )


def generate_distribution_figure(
    groups: Mapping[str, Sequence[float]],
    output: str | Path,
    *,
    title: str = "Distribution by group",
    y_label: str = "Value",
) -> tuple[Path, str]:
    import matplotlib.pyplot as plt

    if len(groups) < 2 or any(len(v) == 0 for v in groups.values()):
        raise ValueError("at least two non-empty groups required")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(groups)
    values = [np.asarray(groups[k], float) for k in labels]
    fig, ax = plt.subplots(figsize=(max(5, 1.15 * len(labels)), 4.5))
    ax.boxplot(values, tick_labels=labels, showfliers=False)
    # Deterministic small horizontal offsets avoid random jitter and preserve reproducibility.
    for i, arr in enumerate(values, start=1):
        offsets = np.linspace(-0.12, 0.12, len(arr)) if len(arr) > 1 else np.array([0.0])
        ax.scatter(i + offsets, arr, s=12, alpha=0.65)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def generate_residual_diagnostics(
    observed: Sequence[float], predicted: Sequence[float], output: str | Path
) -> tuple[Path, str, dict[str, float]]:
    import matplotlib.pyplot as plt

    y = np.asarray(observed, float)
    p = np.asarray(predicted, float)
    if len(y) != len(p) or len(y) < 5:
        raise ValueError("aligned n>=5 required")
    r = y - p
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(p, r, s=16, alpha=0.7)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.set_title("Residual diagnostics")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    metrics = {
        "rmse": float(np.sqrt(np.mean(r * r))),
        "mae": float(np.mean(np.abs(r))),
        "residual_mean": float(np.mean(r)),
    }
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), metrics


def generate_paired_change(
    before: Sequence[float],
    after: Sequence[float],
    output: str | Path,
    *,
    labels: tuple[str, str] = ("Before", "After"),
) -> tuple[Path, str]:
    import matplotlib.pyplot as plt

    a = np.asarray(before, float)
    b = np.asarray(after, float)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("aligned paired data required")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for x, y in zip(a, b, strict=True):
        ax.plot([0, 1], [x, y], marker="o", alpha=0.55)
    ax.set_xticks([0, 1], labels)
    ax.set_ylabel("Value")
    ax.set_title("Paired change")
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


class RenderedFigureAuditor:
    """VLM audit of the actual rendered figure against a data/semantic specification."""

    def __init__(self, vision: VisionProvider):
        self.vision = vision

    async def audit(
        self,
        path: str | Path,
        *,
        plan: FigurePlan,
        expected_values: Mapping[str, float] | None = None,
    ) -> FigureAudit:
        expected_values = expected_values or {}
        raw = await self.vision.analyze_image(
            image_bytes=Path(path).read_bytes(),
            instruction=(
                "Audit this scientific figure against the supplied plan and expected values. Return STRICT JSON "
                "{data_fidelity:0..1,semantic_fidelity:0..1,readability:0..1,accessibility:0..1,issues:[str]}. "
                "Penalize missing labels, unreadable text, wrong relationships, unsupported decorative elements, or numeric mismatch. "
                + json.dumps(
                    {"plan": plan.__dict__, "expected_values": expected_values}, sort_keys=True
                )
            ),
        )
        p = _json(raw)
        scores = [
            float(p[k])
            for k in ("data_fidelity", "semantic_fidelity", "readability", "accessibility")
        ]
        if any(not 0 <= x <= 1 for x in scores):
            raise ValueError("figure audit score outside [0,1]")
        ready = scores[0] >= 0.98 and scores[1] >= 0.95 and scores[2] >= 0.90 and scores[3] >= 0.85
        return FigureAudit(*scores, ready, tuple(str(x) for x in p.get("issues", [])))


class FigureCaptionAgent:
    def __init__(self, provider: ModelProvider):
        self.provider = provider

    async def caption(
        self, *, plan: FigurePlan, data_summary: Mapping[str, object], method: str
    ) -> str:
        raw = await self.provider.complete(
            system=(
                "Write a scientific figure caption from supplied facts only. Return STRICT JSON {caption:str}. "
                "State what is shown, sample size if supplied, uncertainty definition, analysis method, and bounded primary result. Do not infer significance or causality."
            ),
            user=json.dumps(
                {"plan": plan.__dict__, "data_summary": data_summary, "method": method},
                sort_keys=True,
            ),
            temperature=0.0,
        )
        return str(_json(raw).get("caption", ""))


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
