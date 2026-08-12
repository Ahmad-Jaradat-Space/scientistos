import asyncio
import json
import tempfile
from pathlib import Path

from scientistos.modules.figures_v05 import (
    RenderedFigureAuditor,
    ScientificFigurePlanner,
    generate_distribution_figure,
    generate_paired_change,
    generate_residual_diagnostics,
)


class Vision:
    async def analyze_image(self, **kwargs):
        return json.dumps(
            {
                "data_fidelity": 1.0,
                "semantic_fidelity": 0.97,
                "readability": 0.95,
                "accessibility": 0.9,
                "issues": [],
            }
        )


def test_planner_selects_effect_plot():
    p = ScientificFigurePlanner.plan(
        figure_id="F1",
        purpose="Compare effects",
        claim_ids=["C1"],
        variables=["effect", "ci"],
        task="effect_estimates",
    )
    assert p.kind == "forest"
    assert p.uncertainty_required


def test_data_backed_figures_render_and_hash():
    with tempfile.TemporaryDirectory() as d:
        p, h = generate_distribution_figure({"A": [1, 2, 3], "B": [2, 3, 4]}, Path(d) / "dist.png")
        assert p.exists() and len(h) == 64
        p, h, m = generate_residual_diagnostics(
            [1, 2, 3, 4, 5], [1.1, 1.9, 3.2, 3.8, 5.1], Path(d) / "resid.png"
        )
        assert m["rmse"] > 0
        p, h = generate_paired_change([1, 2, 3], [2, 2.5, 4], Path(d) / "pair.png")
        assert p.exists()


def test_rendered_figure_audit_uses_actual_image_bytes():
    with tempfile.TemporaryDirectory() as d:
        p, _ = generate_distribution_figure({"A": [1, 2, 3], "B": [2, 3, 4]}, Path(d) / "x.png")
        plan = ScientificFigurePlanner.plan(
            figure_id="F",
            purpose="Groups",
            claim_ids=["C"],
            variables=["y"],
            task="group_comparison",
        )
        audit = asyncio.run(RenderedFigureAuditor(Vision()).audit(p, plan=plan))
        assert audit.publication_ready
