import pytest

from scientistos.modules.manuscript_agent import EvidenceBoundManuscriptAgent


class P:
    async def complete(self, **kwargs):
        return '{"text":"Verified claim text.","used_claim_ids":["c1"],"used_figure_ids":[]}'


@pytest.mark.asyncio
async def test_manuscript_agent_stays_inside_claim_packet():
    a = EvidenceBoundManuscriptAgent(P())
    d = await a.draft_section(
        title="Results",
        purpose="report",
        claim_packet={"c1": "claim"},
        figure_packet={},
        word_budget=100,
    )
    assert d.used_claim_ids == ("c1",)
