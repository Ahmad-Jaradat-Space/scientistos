import asyncio
import json

from scientistos.modules.manuscript_v04 import (
    ArgumentMap,
    ArgumentNode,
    IterativeManuscriptWriter,
    JournalProfile,
    render_latex,
)


class P:
    def __init__(self):
        self.n = 0

    async def complete(self, **kw):
        self.n += 1
        if self.n == 1:
            return json.dumps(
                {
                    "sections": [{"title": "Results", "purpose": "report", "claim_ids": ["C1"]}],
                    "rationale": "x",
                }
            )
        if self.n == 2:
            return json.dumps(
                {
                    "sections": {"Results": "Claim result [C1]."},
                    "used_claim_ids": ["C1"],
                    "used_source_ids": ["S1"],
                }
            )
        return json.dumps({"issues": [], "revised_sections": {}})


def test_manuscript_pipeline():
    async def go():
        p = P()
        w = IterativeManuscriptWriter(p)
        amap = ArgumentMap((ArgumentNode("C1", "primary", "Results"),))
        j = JournalProfile("J")
        o = await w.build_outline(argument_map=amap, journal=j, claim_packet={"C1": "effect"})
        d = await w.draft_and_refine(
            outline=o,
            claim_packet={"C1": "effect"},
            source_packet={"S1": "source"},
            figure_packet={},
            journal=j,
            refinement_rounds=1,
        )
        assert "Results" in d.sections and "\\section{Results}" in render_latex(d, title="T")

    asyncio.run(go())
