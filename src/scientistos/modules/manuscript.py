from __future__ import annotations

from dataclasses import dataclass

from ..models import ClaimRecord, NodeType
from ..policy import ClaimPolicy
from ..store import GraphStore
from .writing import render_claim


@dataclass(frozen=True)
class CitationAnchor:
    evidence_id: str
    source_id: str
    locator: str


@dataclass(frozen=True)
class ManuscriptSentence:
    claim_id: str
    text: str
    allowed: bool
    citations: tuple[CitationAnchor, ...]
    reason: str


@dataclass(frozen=True)
class SectionRender:
    title: str
    sentences: tuple[ManuscriptSentence, ...]

    @property
    def blocked_claims(self) -> tuple[str, ...]:
        return tuple(s.claim_id for s in self.sentences if not s.allowed)

    def to_markdown(self) -> str:
        lines = [f"## {self.title}", ""]
        for s in self.sentences:
            citation_text = ""
            if s.citations:
                citation_text = " " + " ".join(
                    f"[source:{c.source_id}; {c.locator}]" for c in s.citations
                )
            lines.append(s.text + citation_text)
        return "\n\n".join(lines) + "\n"


class GraphManuscriptRenderer:
    """Render only graph-backed claims; never invent bibliographic or scientific content."""

    def __init__(self, store: GraphStore, policy: ClaimPolicy | None = None):
        self.store = store
        self.policy = policy or ClaimPolicy()

    def render_section(self, title: str, claim_ids: list[str]) -> SectionRender:
        sentences: list[ManuscriptSentence] = []
        for claim_id in claim_ids:
            node_type, payload = self.store.get_node(claim_id)
            if node_type != NodeType.CLAIM:
                raise ValueError(f"{claim_id} is not a claim")
            claim = ClaimRecord.model_validate(payload)
            rendered = render_claim(claim, self.policy)
            anchors: list[CitationAnchor] = []
            for ev_id in claim.evidence_ids:
                ev_type, ev = self.store.get_node(ev_id)
                if ev_type != NodeType.EVIDENCE:
                    continue
                anchors.append(
                    CitationAnchor(
                        evidence_id=ev_id,
                        source_id=str(ev["source_id"]),
                        locator=str(ev["locator"]),
                    )
                )
            sentences.append(
                ManuscriptSentence(
                    claim_id=claim_id,
                    text=rendered.text,
                    allowed=rendered.allowed,
                    citations=tuple(anchors),
                    reason=rendered.reason,
                )
            )
        return SectionRender(title, tuple(sentences))
