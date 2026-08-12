from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FigureSpec:
    figure_id: str
    purpose: str
    kind: str
    x: str | None
    y: str | None
    uncertainty: str | None
    claim_ids: tuple[str, ...]
    grayscale_safe: bool = True
    accessibility_text: str = ""


@dataclass(frozen=True)
class GeneratedFigure:
    path: Path
    sha256: str
    caption: str
    spec: FigureSpec


def generate_xy_figure(
    spec: FigureSpec,
    x_values: Iterable[float],
    y_values: Iterable[float],
    output: str | Path,
    *,
    yerr: Iterable[float] | None = None,
) -> GeneratedFigure:
    """Generate a deterministic data-backed plot. No synthetic visual content is invented."""
    import matplotlib.pyplot as plt

    xs, ys = list(x_values), list(y_values)
    if len(xs) != len(ys) or not xs:
        raise ValueError("x/y must be non-empty and equal length")
    errs = list(yerr) if yerr is not None else None
    if errs is not None and len(errs) != len(xs):
        raise ValueError("yerr length mismatch")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    if spec.kind == "scatter":
        ax.scatter(xs, ys)
    elif spec.kind == "line":
        ax.plot(xs, ys)
    elif spec.kind == "errorbar":
        if errs is None:
            raise ValueError("errorbar figure requires yerr")
        ax.errorbar(xs, ys, yerr=errs, fmt="o")
    else:
        raise ValueError(f"unsupported data figure kind: {spec.kind}")
    if spec.x:
        ax.set_xlabel(spec.x)
    if spec.y:
        ax.set_ylabel(spec.y)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    uncertainty = f" Uncertainty shown as {spec.uncertainty}." if spec.uncertainty else ""
    caption = f"{spec.purpose}.{uncertainty} Linked claims: {', '.join(spec.claim_ids) or 'none'}."
    return GeneratedFigure(path, digest, caption, spec)


def audit_figure_spec(spec: FigureSpec) -> tuple[str, ...]:
    issues: list[str] = []
    if not spec.purpose.strip():
        issues.append("figure purpose is missing")
    if not spec.claim_ids:
        issues.append("figure is not linked to any scientific claim")
    if not spec.grayscale_safe:
        issues.append("figure is not declared grayscale-safe")
    if not spec.accessibility_text.strip():
        issues.append("accessibility text is missing")
    return tuple(issues)
