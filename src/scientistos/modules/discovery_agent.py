from __future__ import annotations

import json
from dataclasses import dataclass

from ..providers.base import ModelProvider


@dataclass(frozen=True)
class ProposedHypothesis:
    statement: str
    rationale: str
    predictions: tuple[str, ...]
    falsifiers: tuple[str, ...]
    novelty_queries: tuple[str, ...]


@dataclass(frozen=True)
class ProposedExperiment:
    title: str
    design: str
    discriminates: tuple[str, ...]
    negative_controls: tuple[str, ...]
    positive_controls: tuple[str, ...]
    primary_outcome: str
    stopping_rule: str
    analysis_plan: str


class DiscoveryAgent:
    """Provider-backed generative layer. State transitions remain owned by the deterministic control plane."""

    def __init__(self, provider: ModelProvider):
        self.provider = provider

    async def propose_hypotheses(
        self, observation_packet: str, *, n: int = 5
    ) -> tuple[ProposedHypothesis, ...]:
        system = (
            "Generate competing, testable scientific hypotheses from supplied observations. Include plausible null/artifact alternatives. "
            "Do not claim novelty; instead generate novelty-search queries. Return STRICT JSON array; each item exactly statement,rationale,predictions,falsifiers,novelty_queries."
        )
        raw = await self.provider.complete(
            system=system, user=f"N={n}\nOBSERVATIONS:\n{observation_packet}", temperature=0.4
        )
        arr = _array(raw)
        out = []
        for x in arr[:n]:
            if set(x) != {"statement", "rationale", "predictions", "falsifiers", "novelty_queries"}:
                raise ValueError("hypothesis contract mismatch")
            out.append(
                ProposedHypothesis(
                    str(x["statement"]),
                    str(x["rationale"]),
                    tuple(map(str, x["predictions"])),
                    tuple(map(str, x["falsifiers"])),
                    tuple(map(str, x["novelty_queries"])),
                )
            )
        return tuple(out)

    async def propose_experiments(
        self, hypotheses: tuple[ProposedHypothesis, ...], *, n: int = 5
    ) -> tuple[ProposedExperiment, ...]:
        system = (
            "Design discriminating experiments for competing hypotheses. Favor experiments that can falsify more than one hypothesis and include controls. "
            "Return STRICT JSON array; each item exactly title,design,discriminates,negative_controls,positive_controls,primary_outcome,stopping_rule,analysis_plan. "
            "Do not execute anything and do not invent observed results."
        )
        raw = await self.provider.complete(
            system=system,
            user=json.dumps([h.__dict__ for h in hypotheses], sort_keys=True),
            temperature=0.2,
        )
        arr = _array(raw)
        out = []
        for x in arr[:n]:
            req = {
                "title",
                "design",
                "discriminates",
                "negative_controls",
                "positive_controls",
                "primary_outcome",
                "stopping_rule",
                "analysis_plan",
            }
            if set(x) != req:
                raise ValueError("experiment proposal contract mismatch")
            out.append(
                ProposedExperiment(
                    str(x["title"]),
                    str(x["design"]),
                    tuple(map(str, x["discriminates"])),
                    tuple(map(str, x["negative_controls"])),
                    tuple(map(str, x["positive_controls"])),
                    str(x["primary_outcome"]),
                    str(x["stopping_rule"]),
                    str(x["analysis_plan"]),
                )
            )
        return tuple(out)


def _array(raw: str) -> list[dict[str, object]]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, list) or any(not isinstance(x, dict) for x in p):
        raise ValueError("expected JSON array of objects")
    return p
