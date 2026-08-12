from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..providers.base import VisionProvider


@dataclass(frozen=True)
class SemanticAtom:
    atom_id: str
    statement: str
    required: bool = True


@dataclass(frozen=True)
class SemanticDiff:
    missing_atoms: tuple[str, ...]
    unsupported_atoms: tuple[str, ...]
    mislabeled_atoms: tuple[str, ...]
    readability_issues: tuple[str, ...]

    @property
    def perfect(self) -> bool:
        return not (
            self.missing_atoms
            or self.unsupported_atoms
            or self.mislabeled_atoms
            or self.readability_issues
        )


class RenderedSemanticDiffAuditor:
    """Compare the rendered visual against an atomized scientific spec, not against a prompt."""

    def __init__(self, vision: VisionProvider):
        self.vision = vision

    async def compare(
        self, image: bytes, *, atoms: Sequence[SemanticAtom], forbidden: Sequence[str] = ()
    ) -> SemanticDiff:
        raw = await self.vision.analyze_image(
            image_bytes=image,
            instruction=(
                "Compare the rendered scientific figure against the semantic contract. Return STRICT JSON "
                '{"present_atom_ids":[str],"unsupported_statements":[str],"mislabeled_atom_ids":[str],"readability_issues":[str]}. '
                "Do not infer hidden meaning. An atom is present only when visibly represented and readable. "
                + json.dumps(
                    {"atoms": [a.__dict__ for a in atoms], "forbidden": list(forbidden)},
                    sort_keys=True,
                )
            ),
        )
        v = raw.strip()
        if v.startswith("```"):
            v = "\n".join(v.splitlines()[1:-1]).strip()
        p = json.loads(v)
        present = set(map(str, p.get("present_atom_ids", [])))
        required = {a.atom_id for a in atoms if a.required}
        return SemanticDiff(
            tuple(sorted(required - present)),
            tuple(map(str, p.get("unsupported_statements", []))),
            tuple(map(str, p.get("mislabeled_atom_ids", []))),
            tuple(map(str, p.get("readability_issues", []))),
        )


def audit_svg_editability(path: str | Path) -> tuple[bool, tuple[str, ...]]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    issues = []
    if "<svg" not in text:
        issues.append("not SVG")
    if "<text" not in text:
        issues.append("labels are not editable SVG text")
    if re.search(r"<image\b", text, re.I):
        issues.append("embedded raster image present")
    if re.search(r"<script\b|javascript:|<foreignObject\b", text, re.I):
        issues.append("active/unsafe SVG content")
    if "viewBox=" not in text:
        issues.append("missing responsive viewBox")
    return not issues, tuple(issues)


JOURNAL_FIGURE_PRESETS = {
    "nature_single": {"width_mm": 89, "min_font_pt": 7, "dpi": 300},
    "nature_double": {"width_mm": 183, "min_font_pt": 7, "dpi": 300},
    "springer_single": {"width_mm": 84, "min_font_pt": 7, "dpi": 300},
    "springer_double": {"width_mm": 174, "min_font_pt": 7, "dpi": 300},
    "ieee_single": {"width_mm": 88.9, "min_font_pt": 8, "dpi": 300},
}


def journal_figure_requirements(name: str) -> dict[str, float]:
    if name not in JOURNAL_FIGURE_PRESETS:
        raise KeyError(name)
    return dict(JOURNAL_FIGURE_PRESETS[name])


def quantitative_fidelity_check(
    plotted: Mapping[str, Sequence[float]],
    source: Mapping[str, Sequence[float]],
    *,
    atol: float = 1e-10,
) -> tuple[bool, tuple[str, ...]]:
    issues = []
    for key, expected in source.items():
        if key not in plotted:
            issues.append(f"missing series {key}")
            continue
        a = list(map(float, plotted[key]))
        b = list(map(float, expected))
        if len(a) != len(b) or any(abs(x - y) > atol for x, y in zip(a, b, strict=True)):
            issues.append(f"numeric mismatch in {key}")
    extras = set(plotted) - set(source)
    if extras:
        issues.append("unexpected series: " + ",".join(sorted(extras)))
    return not issues, tuple(issues)
