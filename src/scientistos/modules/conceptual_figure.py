from __future__ import annotations

import hashlib
import html
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiagramNode:
    id: str
    label: str
    x: float
    y: float


@dataclass(frozen=True)
class DiagramEdge:
    source: str
    target: str
    label: str = ""


def generate_svg_diagram(
    nodes: list[DiagramNode],
    edges: list[DiagramEdge],
    output: str | Path,
    *,
    title: str = "Scientific workflow",
) -> tuple[Path, str]:
    if not nodes:
        raise ValueError("diagram requires nodes")
    by = {n.id: n for n in nodes}
    if any(e.source not in by or e.target not in by for e in edges):
        raise ValueError("edge references unknown node")
    width = 900
    height = 600
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="currentColor"/></marker></defs>',
        f"<title>{html.escape(title)}</title>",
    ]
    for e in edges:
        a, b = by[e.source], by[e.target]
        parts.append(
            f'<line x1="{a.x}" y1="{a.y}" x2="{b.x}" y2="{b.y}" stroke="currentColor" stroke-width="2" marker-end="url(#arrow)"/>'
        )
        if e.label:
            parts.append(
                f'<text x="{(a.x + b.x) / 2}" y="{(a.y + b.y) / 2 - 6}" text-anchor="middle" font-size="13">{html.escape(e.label)}</text>'
            )
    for n in nodes:
        parts.append(
            f'<rect x="{n.x - 70}" y="{n.y - 24}" width="140" height="48" rx="8" fill="white" stroke="currentColor" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{n.x}" y="{n.y + 5}" text-anchor="middle" font-size="14">{html.escape(n.label)}</text>'
        )
    parts.append("</svg>")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()
