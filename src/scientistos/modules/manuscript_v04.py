from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..providers.base import ModelProvider


@dataclass(frozen=True)
class ArgumentNode:
    claim_id: str
    role: str
    section: str
    supports: tuple[str, ...] = ()
    challenges: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArgumentMap:
    nodes: tuple[ArgumentNode, ...]

    def unresolved(self) -> tuple[str, ...]:
        known = {n.claim_id for n in self.nodes}
        refs = {x for n in self.nodes for x in (*n.supports, *n.challenges)}
        return tuple(sorted(refs - known))


@dataclass(frozen=True)
class JournalProfile:
    name: str
    article_type: str = "research_article"
    word_limit: int | None = None
    abstract_limit: int | None = None
    figure_limit: int | None = None
    required_sections: tuple[str, ...] = (
        "Abstract",
        "Introduction",
        "Methods",
        "Results",
        "Discussion",
        "Conclusion",
    )
    style_constraints: tuple[str, ...] = ()


@dataclass(frozen=True)
class ManuscriptDraft:
    sections: Mapping[str, str]
    used_claim_ids: tuple[str, ...]
    used_source_ids: tuple[str, ...]
    revision_notes: tuple[str, ...] = ()


class IterativeManuscriptWriter:
    """PaperOrchestra-like staged composition, but graph/evidence constrained."""

    def __init__(self, writer: ModelProvider, critic: ModelProvider | None = None):
        self.writer = writer
        self.critic = critic or writer

    async def build_outline(
        self, *, argument_map: ArgumentMap, journal: JournalProfile, claim_packet: Mapping[str, str]
    ) -> dict[str, object]:
        system = "Design a scientific manuscript outline. Return STRICT JSON with keys sections and rationale. Each section item has title,purpose,claim_ids. Use only supplied claim IDs."
        user = json.dumps(
            {
                "journal": journal.__dict__,
                "argument_map": [n.__dict__ for n in argument_map.nodes],
                "claims": claim_packet,
            },
            sort_keys=True,
        )
        p = _json(await self.writer.complete(system=system, user=user, temperature=0.0))
        allowed = set(claim_packet)
        for s in p.get("sections", []):
            if any(x not in allowed for x in s.get("claim_ids", [])):
                raise ValueError("outline invented claim ID")
        return p

    async def draft_and_refine(
        self,
        *,
        outline: Mapping[str, object],
        claim_packet: Mapping[str, str],
        source_packet: Mapping[str, str],
        figure_packet: Mapping[str, str],
        journal: JournalProfile,
        refinement_rounds: int = 2,
    ) -> ManuscriptDraft:
        allowed_claims = set(claim_packet)
        allowed_sources = set(source_packet)
        system = (
            "Write a complete scientific manuscript from the supplied outline and verified state only. Return STRICT JSON {sections:{title:text},used_claim_ids:[...],used_source_ids:[...]}. "
            "Never invent methods/results/numbers/references. Preserve uncertainty. Use [MISSING EVIDENCE] when needed. Every literature assertion must be traceable to a supplied source ID."
        )
        payload = {
            "outline": outline,
            "claims": claim_packet,
            "sources": source_packet,
            "figures": figure_packet,
            "journal": journal.__dict__,
        }
        draft = _json(
            await self.writer.complete(
                system=system, user=json.dumps(payload, sort_keys=True), temperature=0.0
            )
        )
        self._validate(draft, allowed_claims, allowed_sources)
        notes = []
        for _ in range(refinement_rounds):
            critique = _json(
                await self.critic.complete(
                    system=(
                        "Audit manuscript for argument coherence, unsupported claims, numeric drift, missing counterevidence, section purpose, and journal fit. Return STRICT JSON {issues:[str],revised_sections:{title:text}}. Revised text may not introduce new scientific claims."
                    ),
                    user=json.dumps(
                        {
                            "draft": draft,
                            "claims": claim_packet,
                            "sources": source_packet,
                            "journal": journal.__dict__,
                        },
                        sort_keys=True,
                    ),
                    temperature=0.0,
                )
            )
            issues = [str(x) for x in critique.get("issues", [])]
            notes.extend(issues)
            revised = critique.get("revised_sections") or {}
            if isinstance(revised, dict):
                draft["sections"] = {**draft.get("sections", {}), **revised}
        return ManuscriptDraft(
            dict(draft.get("sections", {})),
            tuple(str(x) for x in draft.get("used_claim_ids", [])),
            tuple(str(x) for x in draft.get("used_source_ids", [])),
            tuple(notes),
        )

    @staticmethod
    def _validate(
        p: Mapping[str, object], allowed_claims: set[str], allowed_sources: set[str]
    ) -> None:
        c = {str(x) for x in p.get("used_claim_ids", [])}
        s = {str(x) for x in p.get("used_source_ids", [])}
        if not c.issubset(allowed_claims) or not s.issubset(allowed_sources):
            raise ValueError("manuscript referenced undeclared scientific state")
        if not isinstance(p.get("sections"), dict):
            raise ValueError("manuscript sections missing")


def render_latex(draft: ManuscriptDraft, *, title: str, authors: Sequence[str] = ()) -> str:
    def esc(x: str) -> str:
        for a, b in [
            ("\\", "\\textbackslash{}"),
            ("&", "\\&"),
            ("%", "\\%"),
            ("$", "\\$"),
            ("#", "\\#"),
            ("_", "\\_"),
        ]:
            x = x.replace(a, b)
        return x

    lines = [
        "\\documentclass{article}",
        "\\usepackage{graphicx}",
        "\\usepackage{booktabs}",
        "\\begin{document}",
        f"\\title{{{esc(title)}}}",
        f"\\author{{{esc(', '.join(authors))}}}",
        "\\maketitle",
    ]
    for title_, text in draft.sections.items():
        lines += [f"\\section{{{esc(title_)}}}", esc(text)]
    lines.append("\\end{document}")
    return "\n".join(lines)


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
