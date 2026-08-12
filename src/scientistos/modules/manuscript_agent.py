from __future__ import annotations

import json
from dataclasses import dataclass

from ..providers.base import ModelProvider
from .manuscript_pipeline import ManuscriptPlan


@dataclass(frozen=True)
class SectionDraft:
    title: str
    text: str
    used_claim_ids: tuple[str, ...]
    used_figure_ids: tuple[str, ...]


class EvidenceBoundManuscriptAgent:
    """LLM manuscript generation constrained to a frozen set of verified claims and figures."""

    def __init__(self, provider: ModelProvider):
        self.provider = provider

    async def draft_section(
        self,
        *,
        title: str,
        purpose: str,
        claim_packet: dict[str, str],
        figure_packet: dict[str, str],
        word_budget: int,
    ) -> SectionDraft:
        allowed_claims = set(claim_packet)
        allowed_figures = set(figure_packet)
        system = (
            "Write an academic manuscript section using only supplied verified claims/figures. Do not invent methods, results, citations, numbers or literature. "
            'Return STRICT JSON {"text":str,"used_claim_ids":[str],"used_figure_ids":[str]}. If required content is absent, write [MISSING EVIDENCE] in the text. '
            "Preserve uncertainty and causal qualifiers. Avoid strengthening claims."
        )
        user = json.dumps(
            {
                "title": title,
                "purpose": purpose,
                "word_budget": word_budget,
                "claims": claim_packet,
                "figures": figure_packet,
            },
            sort_keys=True,
        )
        raw = await self.provider.complete(system=system, user=user, temperature=0.0)
        p = _parse(raw)
        cids = tuple(str(x) for x in p["used_claim_ids"])
        fids = tuple(str(x) for x in p["used_figure_ids"])
        if any(x not in allowed_claims for x in cids) or any(
            x not in allowed_figures for x in fids
        ):
            raise ValueError("manuscript agent referenced undeclared scientific state")
        return SectionDraft(title, str(p["text"]), cids, fids)

    async def draft_manuscript(
        self, plan: ManuscriptPlan, *, claim_packet: dict[str, str], figure_packet: dict[str, str]
    ) -> tuple[SectionDraft, ...]:
        drafts = []
        for s in plan.sections:
            relevant = {
                k: v
                for k, v in claim_packet.items()
                if not s.required_claim_ids or k in s.required_claim_ids
            }
            figs = {
                k: v
                for k, v in figure_packet.items()
                if not s.required_figure_ids or k in s.required_figure_ids
            }
            drafts.append(
                await self.draft_section(
                    title=s.title,
                    purpose=s.purpose,
                    claim_packet=relevant,
                    figure_packet=figs,
                    word_budget=s.word_budget,
                )
            )
        return tuple(drafts)


def _parse(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict) or set(p) != {"text", "used_claim_ids", "used_figure_ids"}:
        raise ValueError("manuscript JSON contract mismatch")
    if not isinstance(p["used_claim_ids"], list) or not isinstance(p["used_figure_ids"], list):
        raise ValueError("manuscript id arrays invalid")
    return p
