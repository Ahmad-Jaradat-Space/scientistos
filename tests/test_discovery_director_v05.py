import asyncio
import json

from scientistos.modules.discovery_director_v05 import (
    AutonomousDiscoveryDirector,
    ExecutedOutcome,
    _experiment_id,
)


class P:
    async def complete(self, *, system, user, temperature=0):
        if "competing, testable" in system:
            return json.dumps(
                [
                    {
                        "statement": "H1",
                        "rationale": "r",
                        "predictions": ["p"],
                        "falsifiers": ["f"],
                        "novelty_queries": ["q"],
                    },
                    {
                        "statement": "H2",
                        "rationale": "r",
                        "predictions": ["p"],
                        "falsifiers": ["f"],
                        "novelty_queries": ["q"],
                    },
                ]
            )
        if "Design discriminating" in system:
            return json.dumps(
                [
                    {
                        "title": "X",
                        "design": "measure y",
                        "discriminates": ["H1", "H2"],
                        "negative_controls": ["n"],
                        "positive_controls": ["p"],
                        "primary_outcome": "y",
                        "stopping_rule": "one run",
                        "analysis_plan": "compare",
                    }
                ]
            )
        # Derive the deterministic ID exactly as the director does.
        from scientistos.modules.discovery_agent import ProposedExperiment

        e = ProposedExperiment(
            "X", "measure y", ("H1", "H2"), ("n",), ("p",), "y", "one run", "compare"
        )
        eid = _experiment_id(e)
        return json.dumps(
            {
                "experiments": [
                    {
                        "experiment_id": eid,
                        "outcomes": ["up", "down"],
                        "cost": 1,
                        "risk": 0,
                        "feasibility": 1,
                        "likelihoods": {
                            "H1": {"up": 0.9, "down": 0.1},
                            "H2": {"up": 0.1, "down": 0.9},
                        },
                    }
                ]
            }
        )


class X:
    async def execute(self, e):
        return ExecutedOutcome(_experiment_id(e), "up", ("R1",), False)


def test_director_updates_world_and_requires_external_authorization():
    d = AutonomousDiscoveryDirector(P(), X())
    try:
        asyncio.run(
            d.run(
                observation_packet="obs",
                budget=2,
                max_cycles=1,
                external_or_physical_execution=True,
            )
        )
        raise AssertionError("external actuation must require explicit authorization")
    except PermissionError:
        pass
    out = asyncio.run(d.run(observation_packet="obs", budget=2, max_cycles=1))
    assert out.world.beliefs["H1"].probability > out.world.beliefs["H2"].probability
    assert out.cycles and out.cycles[0].outcomes[0].evidence_ids == ("R1",)
