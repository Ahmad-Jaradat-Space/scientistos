from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .document_ingest import enrich_visual_element
from .multimodal_rag import DocumentElement, Modality


@dataclass(frozen=True)
class VisualAnalysis:
    description: str
    semantic_atoms: tuple[str, ...]
    numeric_values: tuple[tuple[str, float], ...]
    axes: tuple[str, ...]
    uncertainty_encoding: str | None
    confidence: float


class VisionProvider(Protocol):
    async def analyze_image(self, *, image_bytes: bytes, instruction: str) -> str: ...


class VisualEvidenceAnalyzer:
    def __init__(self, provider: VisionProvider):
        self.provider = provider

    async def analyze(
        self,
        element: DocumentElement,
        *,
        image_path: str | Path,
        instruction: str = "Extract scientific evidence faithfully.",
    ) -> tuple[DocumentElement, VisualAnalysis]:
        if element.modality not in {Modality.FIGURE, Modality.TABLE}:
            raise ValueError("visual/table element required")
        raw = await self.provider.analyze_image(
            image_bytes=Path(image_path).read_bytes(),
            instruction=instruction
            + " Return STRICT JSON {description:str,semantic_atoms:[str],numeric_values:[{label:str,value:number}],axes:[str],uncertainty_encoding:str|null,confidence:0..1}. Never infer unreadable values.",
        )
        v = raw.strip()
        if v.startswith("```"):
            v = "\n".join(v.splitlines()[1:-1]).strip()
        p = json.loads(v)
        conf = float(p["confidence"])
        if not 0 <= conf <= 1:
            raise ValueError("visual confidence outside [0,1]")
        nums = tuple((str(x["label"]), float(x["value"])) for x in p.get("numeric_values", []))
        analysis = VisualAnalysis(
            str(p["description"]),
            tuple(str(x) for x in p.get("semantic_atoms", [])),
            nums,
            tuple(str(x) for x in p.get("axes", [])),
            p.get("uncertainty_encoding"),
            conf,
        )
        enriched = enrich_visual_element(
            element,
            description=analysis.description,
            structured_data={
                "semantic_atoms": analysis.semantic_atoms,
                "numeric_values": analysis.numeric_values,
                "axes": analysis.axes,
                "uncertainty_encoding": analysis.uncertainty_encoding,
                "confidence": analysis.confidence,
            },
        )
        return enriched, analysis


def parse_markdown_table(
    source_id: str, element_id: str, locator: str, markdown: str
) -> DocumentElement:
    lines = [x.strip() for x in markdown.strip().splitlines() if x.strip()]
    if len(lines) < 2 or "|" not in lines[0]:
        raise ValueError("markdown table required")
    rows = []
    for line in lines:
        if set(line.replace("|", "").replace("-", "").replace(":", "").replace(" ", "")) == set():
            continue
        rows.append([c.strip() for c in line.strip("|").split("|")])
    text = "; ".join(" | ".join(r) for r in rows)
    return DocumentElement(
        source_id,
        element_id,
        Modality.TABLE,
        locator,
        text,
        metadata={"rows": rows, "structured_table": True},
    )
