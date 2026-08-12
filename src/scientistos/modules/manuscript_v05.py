from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..providers.base import ModelProvider
from .manuscript_v04 import JournalProfile


@dataclass(frozen=True)
class CitationUse:
    sentence_id: str
    source_ids: tuple[str, ...]
    claim_ids: tuple[str, ...]


@dataclass(frozen=True)
class SectionArtifact:
    title: str
    text: str
    used_claim_ids: tuple[str, ...]
    used_source_ids: tuple[str, ...]
    used_figure_ids: tuple[str, ...]
    citation_map: tuple[CitationUse, ...]
    used_method_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ManuscriptQuality:
    claim_coverage: float
    citation_coverage: float
    required_section_coverage: float
    unresolved_missing_evidence: int
    duplicate_sentence_rate: float
    numeric_consistency: float
    score: float
    issues: tuple[str, ...]


@dataclass(frozen=True)
class FullManuscript:
    title: str
    abstract: str
    sections: tuple[SectionArtifact, ...]
    quality: ManuscriptQuality
    revision_rounds: int
    critic_history: tuple[tuple[str, ...], ...] = ()


class EvidenceLockedPaperComposer:
    """Full-paper writer with section-specific generation, cross-section audit and iterative repair.

    The writer receives only frozen scientific-state packets. Every sentence containing a scientific
    assertion must map to claim/source IDs. The critic may rewrite prose but cannot add identifiers.
    """

    def __init__(self, writer: ModelProvider, *, critic: ModelProvider | None = None):
        self.writer = writer
        self.critic = critic or writer

    async def compose(
        self,
        *,
        title: str,
        journal: JournalProfile,
        claim_packet: Mapping[str, str],
        source_packet: Mapping[str, str],
        figure_packet: Mapping[str, str] | None = None,
        method_packet: Mapping[str, str] | None = None,
        max_revision_rounds: int = 3,
        target_quality: float = 0.90,
    ) -> FullManuscript:
        figure_packet = figure_packet or {}
        method_packet = method_packet or {}
        outline = await self._outline(title, journal, claim_packet)
        sections = await self._draft_sections(
            outline, claim_packet, source_packet, figure_packet, method_packet
        )
        history: list[tuple[str, ...]] = []
        rounds = 0
        quality = score_manuscript(
            sections,
            journal,
            set(claim_packet),
            evidence_texts=tuple(claim_packet.values())
            + tuple(source_packet.values())
            + tuple(figure_packet.values()),
        )
        while rounds < max_revision_rounds and quality.score < target_quality:
            issues = tuple(quality.issues)
            history.append(issues)
            sections = await self._revise(
                sections, issues, claim_packet, source_packet, figure_packet, method_packet
            )
            rounds += 1
            quality = score_manuscript(
                sections,
                journal,
                set(claim_packet),
                evidence_texts=tuple(claim_packet.values())
                + tuple(source_packet.values())
                + tuple(figure_packet.values()),
            )
        abstract = await self._abstract(title, sections, claim_packet, source_packet, journal)
        _validate_abstract(abstract, claim_packet, sections)
        return FullManuscript(title, abstract, sections, quality, rounds, tuple(history))

    async def _outline(
        self, title: str, journal: JournalProfile, claims: Mapping[str, str]
    ) -> tuple[dict[str, object], ...]:
        raw = await self.writer.complete(
            system=(
                "Design a complete research-paper outline for the target journal. Return STRICT JSON "
                '{"sections":[{"title":str,"purpose":str,"claim_ids":[str],"source_focus":str}]}. '
                "Include every required journal section. Use only supplied claim IDs. Results must carry primary claims; "
                "Discussion must include limitations/counterevidence; Methods cannot invent procedures."
            ),
            user=json.dumps(
                {"title": title, "journal": journal.__dict__, "claims": claims}, sort_keys=True
            ),
            temperature=0.0,
        )
        p = _json(raw)
        rows = p.get("sections", [])
        if not isinstance(rows, list):
            raise ValueError("outline sections missing")
        allowed = set(claims)
        out: list[dict[str, object]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            ids = [str(x) for x in row.get("claim_ids", [])]
            if any(x not in allowed for x in ids):
                raise ValueError("outline invented claim ID")
            out.append(
                {
                    "title": str(row.get("title", "")),
                    "purpose": str(row.get("purpose", "")),
                    "claim_ids": ids,
                    "source_focus": str(row.get("source_focus", "")),
                }
            )
        present = {str(x["title"]).casefold() for x in out}
        for req in journal.required_sections:
            if req.casefold() not in present:
                out.append(
                    {
                        "title": req,
                        "purpose": f"Required {req} section",
                        "claim_ids": [],
                        "source_focus": "",
                    }
                )
        return tuple(out)

    async def _draft_sections(
        self,
        outline: Sequence[Mapping[str, object]],
        claims: Mapping[str, str],
        sources: Mapping[str, str],
        figures: Mapping[str, str],
        methods: Mapping[str, str],
    ) -> tuple[SectionArtifact, ...]:
        async def one(spec: Mapping[str, object]) -> SectionArtifact:
            relevant_ids = [str(x) for x in spec.get("claim_ids", []) if str(x) in claims]
            packet = {x: claims[x] for x in relevant_ids}
            return await self._write_section(
                str(spec.get("title", "")),
                str(spec.get("purpose", "")),
                packet,
                sources,
                figures,
                methods,
            )

        return tuple(await asyncio.gather(*(one(x) for x in outline)))

    async def _write_section(
        self,
        title: str,
        purpose: str,
        claims: Mapping[str, str],
        sources: Mapping[str, str],
        figures: Mapping[str, str],
        methods: Mapping[str, str],
    ) -> SectionArtifact:
        raw = await self.writer.complete(
            system=(
                "Write one academic paper section from frozen evidence. Return STRICT JSON "
                '{"text":str,"used_claim_ids":[str],"used_source_ids":[str],"used_figure_ids":[str],"used_method_ids":[str],'
                '"citation_map":[{"sentence_id":str,"source_ids":[str],"claim_ids":[str]}]}. '
                "No invented method, result, number, citation, or claim. Methods may be stated only from the supplied method packet. Use [MISSING EVIDENCE] when needed. "
                "Every scientific assertion sentence must be represented in citation_map. Preserve hedging and uncertainty."
            ),
            user=json.dumps(
                {
                    "title": title,
                    "purpose": purpose,
                    "claims": claims,
                    "sources": sources,
                    "figures": figures,
                    "methods": methods,
                },
                sort_keys=True,
            ),
            temperature=0.0,
        )
        return _section_from_json(
            title, _json(raw), set(claims), set(sources), set(figures), set(methods)
        )

    async def _revise(
        self,
        sections: Sequence[SectionArtifact],
        issues: Sequence[str],
        claims: Mapping[str, str],
        sources: Mapping[str, str],
        figures: Mapping[str, str],
        methods: Mapping[str, str],
    ) -> tuple[SectionArtifact, ...]:
        out: list[SectionArtifact] = []
        for section in sections:
            raw = await self.critic.complete(
                system=(
                    "Revise this section to fix listed quality issues without changing scientific meaning. Return the same STRICT JSON contract "
                    "as the input section. You may delete unsupported prose, improve structure, and add [MISSING EVIDENCE], but may not introduce any new claim/source/figure IDs."
                ),
                user=json.dumps(
                    {
                        "section": _section_payload(section),
                        "issues": list(issues),
                        "claims": claims,
                        "sources": sources,
                        "figures": figures,
                        "methods": methods,
                    },
                    sort_keys=True,
                ),
                temperature=0.0,
            )
            p = _json(raw)
            out.append(
                _section_from_json(
                    section.title, p, set(claims), set(sources), set(figures), set(methods)
                )
            )
        return tuple(out)

    async def _abstract(
        self,
        title: str,
        sections: Sequence[SectionArtifact],
        claims: Mapping[str, str],
        sources: Mapping[str, str],
        journal: JournalProfile,
    ) -> str:
        raw = await self.writer.complete(
            system=(
                'Write a bounded scientific abstract using ONLY the supplied verified claims and section summaries. Return STRICT JSON {"abstract":str}. '
                "Do not add citations, methods, numbers, or causal language not already present. Preserve uncertainty."
            ),
            user=json.dumps(
                {
                    "title": title,
                    "claims": claims,
                    "journal": journal.__dict__,
                    "sections": {s.title: s.text[:3000] for s in sections},
                },
                sort_keys=True,
            ),
            temperature=0.0,
        )
        return str(_json(raw).get("abstract", ""))


def score_manuscript(
    sections: Sequence[SectionArtifact],
    journal: JournalProfile,
    required_claim_ids: set[str],
    *,
    evidence_texts: Sequence[str] = (),
) -> ManuscriptQuality:
    used_claims = {x for s in sections for x in s.used_claim_ids}
    claim_coverage = len(used_claims & required_claim_ids) / max(1, len(required_claim_ids))
    assertion_sentences = 0
    mapped_sentences = 0
    all_sentences: list[str] = []
    numeric_mentions: dict[str, set[str]] = {}
    missing = 0
    for section in sections:
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", section.text) if x.strip()]
        all_sentences.extend(sents)
        missing += section.text.count("[MISSING EVIDENCE]")
        mapped = {x.sentence_id for x in section.citation_map}
        for idx, sent in enumerate(sents, start=1):
            scientific = bool(
                re.search(
                    r"\b(result|effect|association|increase|decrease|significant|estimate|model|evidence|observed|found|show)\b",
                    sent,
                    re.I,
                )
            ) or bool(re.search(r"\d", sent))
            if scientific:
                assertion_sentences += 1
                if f"S{idx}" in mapped:
                    mapped_sentences += 1
            nums = re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?", sent)
            for num in nums:
                numeric_mentions.setdefault(num, set()).add(section.title)
    citation_coverage = mapped_sentences / max(1, assertion_sentences)
    present = {s.title.casefold() for s in sections}
    required_section_coverage = sum(
        x.casefold() in present for x in journal.required_sections
    ) / max(1, len(journal.required_sections))
    normalized = [re.sub(r"\s+", " ", x.casefold()) for x in all_sentences]
    duplicate_rate = 1 - len(set(normalized)) / max(1, len(normalized))
    # Numeric grounding is mechanical: every scientific number in generated prose must appear in
    # the frozen claim/source/figure packets. Identifiers such as Figure 2 and years are excluded.
    allowed_numbers = _numeric_tokens(" ".join(evidence_texts)) if evidence_texts else set()
    manuscript_numbers = set()
    for sent in all_sentences:
        manuscript_numbers.update(_scientific_numbers(sent))
    unsupported_numbers = sorted(manuscript_numbers - allowed_numbers) if evidence_texts else []
    numeric_consistency = (
        1.0 - len(unsupported_numbers) / max(1, len(manuscript_numbers)) if evidence_texts else 1.0
    )
    issues: list[str] = []
    if claim_coverage < 1:
        issues.append(f"claim coverage {claim_coverage:.2f} below 1.00")
    if citation_coverage < 0.95:
        issues.append(
            f"scientific sentence citation-map coverage {citation_coverage:.2f} below 0.95"
        )
    if required_section_coverage < 1:
        issues.append("required journal sections missing")
    if duplicate_rate > 0.05:
        issues.append("excessive sentence duplication")
    if missing:
        issues.append(f"{missing} unresolved [MISSING EVIDENCE] marker(s)")
    if unsupported_numbers:
        preview = ", ".join(unsupported_numbers[:8])
        issues.append(f"unsupported numeric token(s): {preview}")
    score = (
        0.30 * claim_coverage
        + 0.30 * citation_coverage
        + 0.20 * required_section_coverage
        + 0.10 * (1 - min(1, duplicate_rate * 5))
        + 0.10 * numeric_consistency
    )
    score *= 1 / (1 + 0.05 * missing)
    return ManuscriptQuality(
        claim_coverage,
        citation_coverage,
        required_section_coverage,
        missing,
        duplicate_rate,
        numeric_consistency,
        max(0.0, min(1.0, score)),
        tuple(issues),
    )


def _section_from_json(
    title: str,
    p: Mapping[str, object],
    allowed_claims: set[str],
    allowed_sources: set[str],
    allowed_figures: set[str],
    allowed_methods: set[str] | None = None,
) -> SectionArtifact:
    cids = tuple(str(x) for x in p.get("used_claim_ids", []))
    sids = tuple(str(x) for x in p.get("used_source_ids", []))
    fids = tuple(str(x) for x in p.get("used_figure_ids", []))
    mids = tuple(str(x) for x in p.get("used_method_ids", []))
    allowed_methods = allowed_methods or set()
    if (
        not set(cids).issubset(allowed_claims)
        or not set(sids).issubset(allowed_sources)
        or not set(fids).issubset(allowed_figures)
        or not set(mids).issubset(allowed_methods)
    ):
        raise ValueError("manuscript introduced undeclared scientific state")
    cmap = []
    rows = p.get("citation_map", [])
    if not isinstance(rows, list):
        raise ValueError("citation_map must be list")
    for row in rows:
        if not isinstance(row, dict):
            continue
        rs = tuple(str(x) for x in row.get("source_ids", []))
        rc = tuple(str(x) for x in row.get("claim_ids", []))
        if not set(rs).issubset(allowed_sources) or not set(rc).issubset(allowed_claims):
            raise ValueError("citation_map introduced undeclared state")
        cmap.append(CitationUse(str(row.get("sentence_id", "")), rs, rc))
    return SectionArtifact(title, str(p.get("text", "")), cids, sids, fids, tuple(cmap), mids)


def _section_payload(s: SectionArtifact) -> dict[str, object]:
    return {
        "title": s.title,
        "text": s.text,
        "used_claim_ids": list(s.used_claim_ids),
        "used_source_ids": list(s.used_source_ids),
        "used_figure_ids": list(s.used_figure_ids),
        "used_method_ids": list(s.used_method_ids),
        "citation_map": [
            {
                "sentence_id": x.sentence_id,
                "source_ids": list(x.source_ids),
                "claim_ids": list(x.claim_ids),
            }
            for x in s.citation_map
        ],
    }


def _json(raw: str) -> dict[str, object]:
    value = raw.strip()
    if value.startswith("```"):
        value = "\n".join(value.splitlines()[1:-1]).strip()
    p = json.loads(value)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p


def _validate_abstract(
    abstract: str, claims: Mapping[str, str], sections: Sequence[SectionArtifact]
) -> None:
    allowed = _numeric_tokens(" ".join([*claims.values(), *[s.text for s in sections]]))
    used = _scientific_numbers(abstract)
    unsupported = sorted(used - allowed)
    if unsupported:
        raise ValueError(
            "abstract introduced unsupported numeric token(s): " + ", ".join(unsupported[:8])
        )
    if re.search(r"\[[A-Za-z]*\d+\]", abstract):
        raise ValueError("abstract introduced undeclared citation-like identifier")


def _numeric_tokens(text: str) -> set[str]:
    return {x.rstrip("%") for x in re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?", text)}


def _scientific_numbers(sentence: str) -> set[str]:
    out: set[str] = set()
    for match in re.finditer(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?", sentence):
        token = match.group(0).rstrip("%")
        prefix = sentence[max(0, match.start() - 14) : match.start()].casefold()
        if re.search(r"(?:figure|fig\.?|table|section|eq\.?|equation|ref\.?|appendix)\s*$", prefix):
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if value.is_integer() and 1900 <= value <= 2100:
            continue
        out.add(token)
    return out
