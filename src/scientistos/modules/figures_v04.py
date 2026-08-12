from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..providers.base import ModelProvider, VisionProvider


@dataclass(frozen=True)
class VisualCandidate:
    candidate_id: str
    path: Path
    semantic_score: float
    readability_score: float
    editability_score: float
    audit_notes: tuple[str, ...] = ()


class ImageGenerator(Protocol):
    async def generate(self, *, prompt: str, output: Path) -> Path: ...


class ConceptualFigurePipeline:
    """Retriever/Planner/Stylist/Visualizer/Critic structure with semantic grounding.

    The critic is a vision provider and therefore audits the rendered candidate, not merely its prompt.
    """

    def __init__(self, planner: ModelProvider, critic: VisionProvider, generator: ImageGenerator):
        self.planner = planner
        self.critic = critic
        self.generator = generator

    async def generate(
        self,
        *,
        scientific_spec: Mapping[str, object],
        output_dir: str | Path,
        candidates: int = 3,
        critique_rounds: int = 2,
    ) -> tuple[VisualCandidate, ...]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        plan = _json(
            await self.planner.complete(
                system="Create a publication-quality scientific figure plan. Return STRICT JSON {semantic_atoms:[str],layout:str,style:str,prompt:str}. Every visual atom must come from the supplied scientific specification.",
                user=json.dumps(scientific_spec, sort_keys=True),
                temperature=0.0,
            )
        )
        atoms = tuple(str(x) for x in plan.get("semantic_atoms", []))
        generated = []
        for i in range(candidates):
            path = await self.generator.generate(
                prompt=str(plan["prompt"]) + f"\nCandidate variation {i + 1}.",
                output=out / f"candidate_{i + 1}.png",
            )
            notes = []
            sem = read = edit = 0.0
            for _ in range(critique_rounds):
                audit = _json(
                    await self.critic.analyze_image(
                        image_bytes=path.read_bytes(),
                        instruction="Audit this rendered scientific figure against these semantic atoms and plan: "
                        + json.dumps({"atoms": atoms, "plan": plan}, sort_keys=True)
                        + ". Return STRICT JSON {semantic_score:0..1,readability_score:0..1,editability_score:0..1,issues:[str],revised_prompt:str}. Do not reward aesthetics that distort scientific meaning.",
                    )
                )
                sem = float(audit["semantic_score"])
                read = float(audit["readability_score"])
                edit = float(audit["editability_score"])
                notes.extend(str(x) for x in audit.get("issues", []))
                if sem >= 0.95 and read >= 0.90:
                    break
                path = await self.generator.generate(
                    prompt=str(audit.get("revised_prompt") or plan["prompt"]),
                    output=out / f"candidate_{i + 1}_refined.png",
                )
            generated.append(VisualCandidate(f"C{i + 1}", path, sem, read, edit, tuple(notes)))
        return tuple(
            sorted(
                generated,
                key=lambda x: (x.semantic_score, x.readability_score, x.editability_score),
                reverse=True,
            )
        )


def generate_forest_plot(
    effects: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    labels: Sequence[str],
    output: str | Path,
    *,
    title: str = "Effect estimates",
) -> tuple[Path, str]:
    import matplotlib.pyplot as plt

    if not (len(effects) == len(lower) == len(upper) == len(labels)) or not effects:
        raise ValueError("aligned non-empty inputs required")
    y = np.arange(len(effects))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(effects) + 1)))
    err = np.vstack(
        [np.asarray(effects) - np.asarray(lower), np.asarray(upper) - np.asarray(effects)]
    )
    ax.errorbar(effects, y, xerr=err, fmt="o", capsize=3)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_title(title)
    ax.set_xlabel("Effect (95% CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def generate_calibration_plot(
    predicted: Sequence[float], observed: Sequence[int], output: str | Path, *, bins: int = 10
) -> tuple[Path, str, float]:
    import matplotlib.pyplot as plt

    p = np.asarray(predicted, float)
    y = np.asarray(observed, float)
    if len(p) != len(y) or len(p) < bins:
        raise ValueError("aligned data with at least bins observations required")
    edges = np.linspace(0, 1, bins + 1)
    xs = []
    ys = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < (hi if hi < 1 else hi + 1e-9))
        if m.any():
            xs.append(float(p[m].mean()))
            ys.append(float(y[m].mean()))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.plot(xs, ys, marker="o")
    ax.set(xlabel="Predicted probability", ylabel="Observed frequency", title="Calibration")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    brier = float(np.mean((p - y) ** 2))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), brier


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
