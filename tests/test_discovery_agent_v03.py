import pytest

from scientistos.modules.discovery_agent import DiscoveryAgent


class P:
    async def complete(self, system, user, temperature):
        if system.lower().startswith("generate competing"):
            return '[{"statement":"H1","rationale":"r","predictions":["p"],"falsifiers":["f"],"novelty_queries":["q"]}]'
        return '[{"title":"E1","design":"d","discriminates":["H1"],"negative_controls":["n"],"positive_controls":["p"],"primary_outcome":"y","stopping_rule":"fixed n","analysis_plan":"preregistered"}]'


@pytest.mark.asyncio
async def test_discovery_agent_proposes_testable_objects():
    a = DiscoveryAgent(P())
    hs = await a.propose_hypotheses("obs", n=1)
    ex = await a.propose_experiments(hs, n=1)
    assert hs[0].falsifiers and ex[0].negative_controls
