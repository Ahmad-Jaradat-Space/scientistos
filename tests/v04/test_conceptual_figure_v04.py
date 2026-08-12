import asyncio
import json
from pathlib import Path

from scientistos.modules.figures_v04 import ConceptualFigurePipeline


class P:
    async def complete(self, **kw):
        return json.dumps(
            {
                "semantic_atoms": ["A causes B"],
                "layout": "left-right",
                "style": "academic",
                "prompt": "draw A to B",
            }
        )


class V:
    async def analyze_image(self, **kw):
        return json.dumps(
            {
                "semantic_score": 0.97,
                "readability_score": 0.93,
                "editability_score": 0.8,
                "issues": [],
                "revised_prompt": "same",
            }
        )


class G:
    async def generate(self, *, prompt, output):
        output.write_bytes(b"png")
        return output


def test_conceptual_pipeline(tmp_path: Path):
    async def go():
        c = await ConceptualFigurePipeline(P(), V(), G()).generate(
            scientific_spec={"claim": "A causes B"}, output_dir=tmp_path, candidates=2
        )
        assert c[0].semantic_score > 0.95

    asyncio.run(go())
