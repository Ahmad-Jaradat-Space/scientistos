from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..providers.base import EmbeddingProvider, ModelProvider
from .multimodal_rag import DocumentElement, Modality
from .retrieval_v04 import HybridScientificRetriever, RankedEvidence


@dataclass(frozen=True)
class SemanticRetrievalResult:
    hits: tuple[RankedEvidence, ...]
    embedding_model_used: bool
    reranker_used: bool


class SemanticHybridRetriever:
    """Production async hybrid retrieval: BM25 + dense embeddings + LLM/cross-encoder-style rerank."""

    def __init__(
        self,
        elements: list[DocumentElement],
        embedding_provider: EmbeddingProvider | None = None,
        reranker: ModelProvider | None = None,
    ):
        self.elements = elements
        self.embedding_provider = embedding_provider
        self.reranker = reranker
        self.core = HybridScientificRetriever(elements)

    async def retrieve(
        self,
        query: str,
        *,
        limit: int = 12,
        candidate_pool: int = 40,
        required_modalities: tuple[Modality, ...] = (),
    ) -> SemanticRetrievalResult:
        dense = None
        if self.embedding_provider:
            vecs = await self.embedding_provider.embed([query, *[e.text for e in self.elements]])
            q = np.asarray(vecs[0], float)
            dense = {}
            for e, v in zip(self.elements, vecs[1:], strict=True):
                x = np.asarray(v, float)
                denom = np.linalg.norm(q) * np.linalg.norm(x)
                dense[e.element_id] = float(q @ x / denom) if denom else 0.0
        initial = self.core.retrieve(
            query,
            limit=min(candidate_pool, len(self.elements)),
            dense_scores=dense,
            required_modalities=required_modalities,
        )
        rr = None
        if self.reranker and initial:
            packet = [
                {
                    "id": h.element.element_id,
                    "source": h.element.source_id,
                    "locator": h.element.locator,
                    "modality": h.element.modality.value,
                    "text": h.element.text[:4000],
                }
                for h in initial
            ]
            raw = await self.reranker.complete(
                system="Rerank evidence candidates for the scientific query. Return STRICT JSON {scores:[{id:str,score:0..1}]}. Prefer direct claim-bearing evidence and exact quantitative/visual support; do not reward prestige.",
                user=json.dumps({"query": query, "candidates": packet}, sort_keys=True),
                temperature=0.0,
            )
            v = raw.strip()
            if v.startswith("```"):
                v = "\n".join(v.splitlines()[1:-1]).strip()
            p = json.loads(v)
            rr = {
                str(x["id"]): float(x["score"])
                for x in p.get("scores", [])
                if str(x["id"]) in {h.element.element_id for h in initial}
            }
        final = self.core.retrieve(
            query,
            limit=limit,
            dense_scores=dense,
            rerank_scores=rr,
            required_modalities=required_modalities,
        )
        return SemanticRetrievalResult(
            final, self.embedding_provider is not None, self.reranker is not None
        )
