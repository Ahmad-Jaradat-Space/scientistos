import asyncio
import json
from pathlib import Path

from scientistos.modules.figures_v05 import ScientificFigurePlanner
from scientistos.modules.reference_figures_v05 import (
    FigureReference,
    ReferenceDrivenFigurePipeline,
    ReferenceFigureRetriever,
)


class P:
    async def complete(self, *, system, user, temperature=0):
        if "Plan a scientific" in system:
            return json.dumps(
                {
                    "layout": "left-to-right",
                    "semantic_atoms": ["signal improves accuracy"],
                    "forbidden_inferences": ["causality"],
                    "prompt": "show signal to accuracy relationship",
                }
            )
        return json.dumps(
            {"style": "clean", "prompt_suffix": "academic vector diagram, restrained labels"}
        )


class G:
    async def generate(self, *, prompt, reference_images, output):
        Path(output).write_bytes(b"img")
        return Path(output)


class V:
    async def analyze_image(self, *, image_bytes, instruction, media_type="image/png"):
        return json.dumps(
            {
                "data_fidelity": 0.99,
                "semantic_fidelity": 0.98,
                "readability": 0.95,
                "accessibility": 0.9,
                "issues": [],
                "revised_prompt": "",
            }
        )


def test_reference_driven_figure_pipeline_uses_references_and_rendered_critic(tmp_path: Path):
    refp = tmp_path / "r.png"
    refp.write_bytes(b"r")
    retr = ReferenceFigureRetriever(
        [
            FigureReference(
                "R1", refp, "signal accuracy scientific workflow", style_notes="clean vector"
            )
        ]
    )
    pipe = ReferenceDrivenFigurePipeline(
        planner=P(), stylist=P(), critic=V(), generator=G(), retriever=retr
    )
    plan = ScientificFigurePlanner.plan(
        figure_id="F1",
        purpose="signal improves accuracy",
        claim_ids=["C1"],
        variables=["signal", "accuracy"],
        task="relationship",
    )
    out = asyncio.run(
        pipe.generate(
            plan=plan, scientific_spec="signal improves accuracy", output=tmp_path / "out.png"
        )
    )
    assert out.audit.publication_ready and out.reference_ids == ("R1",)
