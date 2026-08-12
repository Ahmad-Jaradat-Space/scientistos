from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from ..providers.base import ModelProvider
from .multimodal_rag import Modality
from .rag_v05 import DeepRAGAnswer, DeepScientificRAG
from .retrieval_v04 import RankedEvidence
from .semantic_retrieval_v04 import SemanticRetrievalResult


class Retriever(Protocol):
    async def retrieve(
        self, query: str, *, limit: int = 12, **kwargs
    ) -> SemanticRetrievalResult: ...


@dataclass(frozen=True)
class RetrievalBudget:
    max_queries: int = 16
    max_unique_evidence: int = 100
    max_rounds: int = 6
    min_sources: int = 4


@dataclass(frozen=True)
class AgenticRAGTrace:
    queries: tuple[str, ...]
    unique_evidence: int
    unique_sources: int
    rounds: int
    reset_count: int
    stopped_reason: str


@dataclass(frozen=True)
class AgenticRAGResult:
    answer: DeepRAGAnswer
    trace: AgenticRAGTrace


class BudgetedAgenticRAG:
    """PaperQA-like search/gather/answer loop with explicit evidence budgets and failure recovery."""

    def __init__(
        self,
        retriever: Retriever,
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
        budget: RetrievalBudget = RetrievalBudget(),
        require_visual: bool = False,
    ) -> AgenticRAGResult:
        pending = [question]
        seen = set()
        evidence: dict[str, RankedEvidence] = {}
        rounds = 0
        resets = 0
        reason = "budget_exhausted"
        last_answer = None
        while (
            rounds < budget.max_rounds
            and len(seen) < budget.max_queries
            and len(evidence) < budget.max_unique_evidence
        ):
            rounds += 1
            batch = []
            for q in pending:
                k = " ".join(q.casefold().split())
                if k not in seen:
                    seen.add(k)
                    batch.append(q)
                if len(batch) >= 4 or len(seen) >= budget.max_queries:
                    break
            if not batch:
                reason = "no_new_queries"
                break
            for q in batch:
                req = (Modality.FIGURE, Modality.TABLE) if require_visual else ()
                r = await self.retriever.retrieve(q, limit=16, required_modalities=req)
                for h in r.hits:
                    if (
                        h.element.element_id not in evidence
                        or h.score > evidence[h.element.element_id].score
                    ):
                        evidence[h.element.element_id] = h
            static = _Static(
                tuple(sorted(evidence.values(), key=lambda h: h.score, reverse=True)[:50])
            )
            last_answer = await DeepScientificRAG(
                static, self.writer, verifier=self.verifier
            ).answer(question, limit=40, require_visual=require_visual)
            sources = {h.element.source_id for h in evidence.values()}
            packet = {
                "question": question,
                "queries": batch,
                "evidence_count": len(evidence),
                "source_count": len(sources),
                "answer_valid": last_answer.audit.valid,
                "abstained": last_answer.abstained,
                "warnings": list(last_answer.audit.warnings),
            }
            raw = await self.planner.complete(
                system=(
                    'Control an iterative scientific evidence search. Return STRICT JSON {"action":"stop|search|reset","queries":[str],"reason":str}. '
                    "Stop only if the answer is supported and source diversity is adequate. Search for missing facets/contradictions when evidence is incomplete. "
                    "Reset only if the accumulated context is misleading or internally conflicting; reset means start a fresh evidence pool with new queries."
                ),
                user=json.dumps(packet, sort_keys=True),
                temperature=0,
            )
            v = raw.strip()
            if v.startswith("```"):
                v = "\n".join(v.splitlines()[1:-1]).strip()
            p = json.loads(v)
            action = str(p.get("action", "search"))
            pending = [str(x) for x in p.get("queries", []) if str(x).strip()]
            if (
                action == "stop"
                and last_answer.audit.valid
                and not last_answer.abstained
                and len(sources) >= budget.min_sources
            ):
                reason = "planner_stop"
                break
            if action == "reset":
                evidence.clear()
                resets += 1
                reason = "reset"
            if not pending:
                pending = [
                    question + " limitations contradictory evidence",
                    question + " independent replication",
                ]
        if last_answer is None:
            static = _Static(())
            last_answer = await DeepScientificRAG(
                static, self.writer, verifier=self.verifier
            ).answer(question)
        return AgenticRAGResult(
            last_answer,
            AgenticRAGTrace(
                tuple(seen),
                len(evidence),
                len({h.element.source_id for h in evidence.values()}),
                rounds,
                resets,
                reason,
            ),
        )


class _Static:
    def __init__(self, hits):
        self.hits = hits

    async def retrieve(self, query, *, limit=12, candidate_pool=40, required_modalities=()):
        return SemanticRetrievalResult(tuple(self.hits[:limit]), False, True)
