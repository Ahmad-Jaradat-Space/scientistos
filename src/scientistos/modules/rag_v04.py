from __future__ import annotations

import json
from dataclasses import dataclass

from ..providers.base import ModelProvider
from .multimodal_rag import Modality
from .security import wrap_untrusted_evidence
from .semantic_retrieval_v04 import SemanticHybridRetriever, SemanticRetrievalResult


@dataclass(frozen=True)
class AtomicAnswer:
    text: str
    evidence_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    confidence: float
    requires_visual: bool = False


@dataclass(frozen=True)
class ScientificAnswer:
    atoms: tuple[AtomicAnswer, ...]
    retrieval: SemanticRetrievalResult
    abstained: bool
    unsupported_claims: tuple[str, ...] = ()


class FullScientificRAG:
    """Evidence-atomic scientific RAG with hybrid retrieval and citation enforcement."""

    def __init__(self, retriever: SemanticHybridRetriever, provider: ModelProvider):
        self.retriever = retriever
        self.provider = provider

    async def answer(
        self, query: str, *, limit: int = 12, require_visual: bool = False
    ) -> ScientificAnswer:
        req = (Modality.FIGURE, Modality.TABLE) if require_visual else ()
        ret = await self.retriever.retrieve(query, limit=limit, required_modalities=req)
        if not ret.hits:
            return ScientificAnswer((), ret, True)
        allowed = {h.element.element_id: h.element for h in ret.hits}
        packet = []
        for h in ret.hits:
            e = h.element
            packet.append(
                {
                    "element_id": e.element_id,
                    "source_id": e.source_id,
                    "locator": e.locator,
                    "modality": e.modality.value,
                    "text": wrap_untrusted_evidence(e.text),
                    "visual_enrichment": e.metadata.get("visual_enrichment"),
                }
            )
        system = (
            "Synthesize a scientific answer only from supplied evidence. Return STRICT JSON {atoms:[{text:str,evidence_ids:[str],confidence:0..1,requires_visual:bool}],abstained:bool,unsupported_claims:[str]}. "
            "Each substantive atom must cite the exact evidence elements that support it. Numeric claims require direct numeric evidence. If a claim needs chart/table evidence, requires_visual=true and at least one cited visual/table element must be present. Do not resolve contradictions silently; state them or abstain."
        )
        raw = await self.provider.complete(
            system=system,
            user=json.dumps({"query": query, "evidence": packet}, sort_keys=True),
            temperature=0.0,
        )
        v = raw.strip()
        if v.startswith("```"):
            v = "\n".join(v.splitlines()[1:-1]).strip()
        p = json.loads(v)
        atoms = []
        for a in p.get("atoms", []):
            ids = tuple(str(x) for x in a["evidence_ids"])
            if not ids or any(x not in allowed for x in ids):
                raise ValueError("answer cites undeclared evidence")
            needs = bool(a.get("requires_visual", False))
            if needs and not any(
                allowed[x].modality in {Modality.FIGURE, Modality.TABLE} for x in ids
            ):
                raise ValueError("visual claim lacks visual evidence")
            sources = tuple(sorted({allowed[x].source_id for x in ids}))
            atoms.append(AtomicAnswer(str(a["text"]), ids, sources, float(a["confidence"]), needs))
        return ScientificAnswer(
            tuple(atoms),
            ret,
            bool(p.get("abstained", False)),
            tuple(str(x) for x in p.get("unsupported_claims", [])),
        )
