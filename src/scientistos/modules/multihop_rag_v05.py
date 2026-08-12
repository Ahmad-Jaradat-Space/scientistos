from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from ..providers.base import ModelProvider
from .multimodal_rag import Modality
from .rag_v05 import DeepRAGAnswer, DeepScientificRAG
from .retrieval_v04 import RankedEvidence
from .semantic_retrieval_v04 import SemanticRetrievalResult


class AsyncScientificRetriever(Protocol):
    async def retrieve(
        self, query: str, *, limit: int = 12, **kwargs
    ) -> SemanticRetrievalResult: ...


@dataclass(frozen=True)
class ResearchRound:
    queries: tuple[str, ...]
    retrieved_element_ids: tuple[str, ...]
    unresolved_questions: tuple[str, ...]
    contradictions_to_probe: tuple[str, ...]


@dataclass(frozen=True)
class MultiHopRAGResult:
    answer: DeepRAGAnswer
    rounds: tuple[ResearchRound, ...]
    unique_evidence: int
    unique_sources: int


class MultiHopScientificRAG:
    """Iterative local/full-text evidence research before atomic answer generation.

    The planner may propose additional *queries*, but cannot add evidence. Follow-up searches target
    unresolved subquestions, alternative explanations, and contradictions. Final answer generation
    receives only the union of actually retrieved original elements.
    """

    def __init__(
        self,
        retriever: AsyncScientificRetriever,
        planner: ModelProvider,
        writer: ModelProvider,
        *,
        verifier: ModelProvider | None = None,
    ):
        self.retriever = retriever
        self.planner = planner
        self.writer = writer
        self.verifier = verifier

    async def answer(
        self,
        question: str,
        *,
        max_rounds: int = 4,
        queries_per_round: int = 4,
        per_query_limit: int = 10,
        final_limit: int = 30,
        require_visual: bool = False,
    ) -> MultiHopRAGResult:
        pending = [question]
        seen_queries = set()
        best: dict[str, RankedEvidence] = {}
        rounds = []
        for _ in range(max_rounds):
            current = []
            for q in pending:
                key = " ".join(q.casefold().split())
                if key not in seen_queries:
                    seen_queries.add(key)
                    current.append(q)
                if len(current) >= queries_per_round:
                    break
            if not current:
                break
            round_ids = []
            for q in current:
                req = (Modality.FIGURE, Modality.TABLE) if require_visual else ()
                result = await self.retriever.retrieve(
                    q, limit=per_query_limit, required_modalities=req
                )
                for hit in result.hits:
                    round_ids.append(hit.element.element_id)
                    prev = best.get(hit.element.element_id)
                    if prev is None or hit.score > prev.score:
                        best[hit.element.element_id] = hit
            packet = [
                {
                    "id": h.element.element_id,
                    "source": h.element.source_id,
                    "locator": h.element.locator,
                    "modality": h.element.modality.value,
                    "text": h.element.text[:2500],
                }
                for h in sorted(best.values(), key=lambda h: h.score, reverse=True)[:50]
            ]
            raw = await self.planner.complete(
                system=(
                    "Inspect retrieved scientific evidence coverage and decide what remains unresolved. Return STRICT JSON "
                    "{unresolved_questions:[str],contradictions_to_probe:[str],followup_queries:[str],stop:bool}. "
                    "Follow-up queries must target missing evidence, conflicting evidence, boundary conditions, methods, or alternative explanations. "
                    "Do not answer the scientific question and do not invent sources."
                ),
                user=json.dumps(
                    {"question": question, "queries": current, "evidence": packet}, sort_keys=True
                ),
                temperature=0.0,
            )
            p = _json(raw)
            unresolved = tuple(str(x) for x in p.get("unresolved_questions", []) if str(x).strip())
            contra = tuple(str(x) for x in p.get("contradictions_to_probe", []) if str(x).strip())
            rounds.append(
                ResearchRound(tuple(current), tuple(dict.fromkeys(round_ids)), unresolved, contra)
            )
            if bool(p.get("stop", False)):
                break
            pending = [str(x) for x in p.get("followup_queries", []) if str(x).strip()]
            if not pending:
                break
        ordered = sorted(best.values(), key=lambda h: h.score, reverse=True)[:final_limit]
        static = _StaticRetriever(tuple(ordered))
        answer = await DeepScientificRAG(static, self.writer, verifier=self.verifier).answer(
            question, limit=final_limit, require_visual=require_visual
        )
        return MultiHopRAGResult(
            answer, tuple(rounds), len(best), len({h.element.source_id for h in best.values()})
        )


class _StaticRetriever:
    def __init__(self, hits: tuple[RankedEvidence, ...]):
        self.hits = hits

    async def retrieve(
        self,
        query: str,
        *,
        limit: int = 12,
        candidate_pool: int = 40,
        required_modalities: tuple[Modality, ...] = (),
    ):
        selected = list(self.hits)
        for modality in required_modalities:
            if not any(h.element.modality == modality for h in selected):
                continue
        return SemanticRetrievalResult(tuple(selected[:limit]), False, True)


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
