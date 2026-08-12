from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..providers.base import EmbeddingProvider, ModelProvider, VisionProvider
from .figures_v05 import FigureAudit, FigurePlan


@dataclass(frozen=True)
class FigureReference:
    reference_id: str
    image_path: Path
    description: str
    domain: str = "general"
    style_notes: str = ""


class ReferenceImageGenerator(Protocol):
    async def generate(
        self, *, prompt: str, reference_images: Sequence[Path], output: Path
    ) -> Path: ...


class ReferenceFigureRetriever:
    def __init__(
        self, references: Sequence[FigureReference], embedding: EmbeddingProvider | None = None
    ):
        self.references = tuple(references)
        self.embedding = embedding

    async def retrieve(self, query: str, *, limit: int = 4) -> tuple[FigureReference, ...]:
        if not self.references:
            return ()
        if self.embedding:
            rows = await self.embedding.embed(
                [query, *[r.description + " " + r.style_notes for r in self.references]]
            )
            q = np.asarray(rows[0], float)
            scored = []
            for r, v in zip(self.references, rows[1:], strict=True):
                x = np.asarray(v, float)
                den = np.linalg.norm(q) * np.linalg.norm(x)
                scored.append((float(q @ x / den) if den else 0, r))
        else:
            qt = set(_tokens(query))
            scored = [
                (
                    len(qt & set(_tokens(r.description + " " + r.style_notes)))
                    / math.sqrt(
                        max(1, len(qt))
                        * max(1, len(set(_tokens(r.description + " " + r.style_notes))))
                    ),
                    r,
                )
                for r in self.references
            ]
        return tuple(r for _, r in sorted(scored, key=lambda x: x[0], reverse=True)[:limit])


@dataclass(frozen=True)
class ReferenceDrivenFigureResult:
    path: Path
    audit: FigureAudit
    reference_ids: tuple[str, ...]
    rounds: int
    final_prompt: str


class ReferenceDrivenFigurePipeline:
    """PaperBanana-like retrieve→plan→style→visualize→critic pipeline with semantic locks."""

    def __init__(
        self,
        *,
        planner: ModelProvider,
        stylist: ModelProvider,
        critic: VisionProvider,
        generator: ReferenceImageGenerator,
        retriever: ReferenceFigureRetriever,
    ):
        self.planner = planner
        self.stylist = stylist
        self.critic = critic
        self.generator = generator
        self.retriever = retriever

    async def generate(
        self, *, plan: FigurePlan, scientific_spec: str, output: str | Path, max_rounds: int = 3
    ) -> ReferenceDrivenFigureResult:
        refs = await self.retriever.retrieve(plan.purpose + " " + scientific_spec, limit=4)
        ref_packet = [
            {
                "id": r.reference_id,
                "description": r.description,
                "style_notes": r.style_notes,
                "domain": r.domain,
            }
            for r in refs
        ]
        raw = await self.planner.complete(
            system=(
                "Plan a scientific conceptual figure from the semantic specification. Return STRICT JSON {layout:str,semantic_atoms:[str],forbidden_inferences:[str],prompt:str}. "
                "Every semantic atom must be entailed by the supplied scientific specification. References guide layout only, never scientific content."
            ),
            user=json.dumps(
                {
                    "figure_plan": plan.__dict__,
                    "scientific_spec": scientific_spec,
                    "references": ref_packet,
                },
                sort_keys=True,
            ),
            temperature=0.0,
        )
        p = _json(raw)
        atoms = tuple(str(x) for x in p.get("semantic_atoms", []))
        allowed_text = (
            plan.purpose + " " + scientific_spec + " " + " ".join(plan.semantic_atoms)
        ).casefold()
        # Weak mechanical anti-invention gate: each atom must overlap the supplied scientific vocabulary.
        for atom in atoms:
            if not set(_tokens(atom)) & set(_tokens(allowed_text)):
                raise ValueError("figure planner introduced an unrelated semantic atom")
        style = _json(
            await self.stylist.complete(
                system=(
                    "Synthesize an academic visual style from reference descriptions without copying scientific content. Return STRICT JSON {style:str,prompt_suffix:str}. "
                    "Prioritize readability, restrained hierarchy, grayscale robustness, color-blind accessibility, and editable-looking structure."
                ),
                user=json.dumps(
                    {"references": ref_packet, "layout": p.get("layout", "")}, sort_keys=True
                ),
                temperature=0.0,
            )
        )
        prompt = str(p.get("prompt", "")) + "\n" + str(style.get("prompt_suffix", ""))
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        rounds = 0
        audit = None
        while rounds < max_rounds:
            path = await self.generator.generate(
                prompt=prompt, reference_images=[r.image_path for r in refs], output=out
            )
            vr = _json(
                await self.critic.analyze_image(
                    image_bytes=path.read_bytes(),
                    instruction=(
                        "Audit the ACTUAL rendered scientific figure. Return STRICT JSON {data_fidelity:0..1,semantic_fidelity:0..1,readability:0..1,accessibility:0..1,issues:[str],revised_prompt:str}. "
                        "The figure must contain all required semantic atoms, no unsupported scientific relation, readable labels, and no misleading decorative encodings. "
                        + json.dumps(
                            {
                                "required_atoms": atoms,
                                "forbidden_inferences": p.get("forbidden_inferences", []),
                                "plan": plan.__dict__,
                            },
                            sort_keys=True,
                        )
                    ),
                )
            )
            scores = [
                float(vr[k])
                for k in ("data_fidelity", "semantic_fidelity", "readability", "accessibility")
            ]
            if any(not 0 <= x <= 1 for x in scores):
                raise ValueError("critic score outside [0,1]")
            ready = (
                scores[0] >= 0.98 and scores[1] >= 0.95 and scores[2] >= 0.90 and scores[3] >= 0.85
            )
            audit = FigureAudit(*scores, ready, tuple(str(x) for x in vr.get("issues", [])))
            rounds += 1
            if ready:
                break
            prompt = str(vr.get("revised_prompt") or prompt)
        assert audit is not None
        return ReferenceDrivenFigureResult(
            path, audit, tuple(r.reference_id for r in refs), rounds, prompt
        )


def _tokens(x: str):
    return re.findall(r"[a-z0-9]+", x.casefold())


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
