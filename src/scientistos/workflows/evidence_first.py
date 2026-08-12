from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..engine import ResearchEngine
from ..models import EvidenceRecord, EvidenceVerification, SourceRecord
from ..modules.corpus import LocalCorpus
from ..modules.evidence import (
    ClaimVerifier,
    EvidencePassage,
    IndependentVerificationPanel,
    VerificationPanelResult,
)
from ..modules.literature import LiteratureBackend, Work, canonical_work_key
from ..modules.search_strategy import SearchPlan, SearchRunReport, execute_search_plan
from ..modules.security import scan_retrieved_text


@dataclass(frozen=True)
class IngestedWork:
    work: Work
    source: SourceRecord
    newly_created: bool


@dataclass(frozen=True)
class RetrievedCandidate:
    passage: EvidencePassage
    retrieval_score: float
    injection_findings: int


class EvidenceFirstWorkflow:
    """Connect literature discovery, local retrieval, verification, and the immutable graph."""

    def __init__(self, db_path: str | Path, corpus_path: str | Path | None = None):
        self.engine = ResearchEngine(db_path)
        self.corpus = LocalCorpus(corpus_path or Path(db_path).with_suffix(".corpus.db"))

    def _source_index(self) -> dict[str, str]:
        index: dict[str, str] = {}
        for row in self.engine.store.list_nodes():
            if row["node_type"] != "source":
                continue
            payload = row["payload"]
            doi = (payload.get("doi") or "").strip().lower()
            title = " ".join((payload.get("title") or "").lower().split())
            if doi:
                index[f"doi:{doi}"] = row["id"]
            if title:
                index[f"title:{title}"] = row["id"]
        return index

    def ingest_works(self, works: list[Work] | tuple[Work, ...]) -> list[IngestedWork]:
        existing = self._source_index()
        out: list[IngestedWork] = []
        for work in works:
            key = canonical_work_key(work)
            source_id = existing.get(key)
            if source_id:
                _, payload = self.engine.store.get_node(source_id)
                out.append(IngestedWork(work, SourceRecord.model_validate(payload), False))
                continue
            source = SourceRecord(
                title=work.title,
                doi=work.doi,
                url=work.url,
                year=work.year,
                publication_date=work.publication_date,
                authors=list(work.authors),
                abstract=work.abstract,
                venue=work.venue,
                citation_count=work.citation_count,
                open_access_url=work.open_access_url,
                provider=work.provider,
                provider_id=work.provider_id,
                retraction_status=(
                    "retracted"
                    if work.retracted
                    else "not_retracted"
                    if work.retracted is False
                    else "unknown"
                ),
                metadata={"upstream": work.metadata},
            )
            self.engine.add_source(source)
            existing[key] = source.id
            out.append(IngestedWork(work, source, True))
        return out

    async def search_and_ingest(
        self,
        plan: SearchPlan,
        backends: list[LiteratureBackend],
        *,
        per_query_limit: int = 20,
        total_limit: int = 200,
    ) -> tuple[SearchRunReport, list[IngestedWork]]:
        report = await execute_search_plan(
            plan, backends, per_query_limit=per_query_limit, total_limit=total_limit
        )
        return report, self.ingest_works(report.works)

    def index_source_text(self, source_id: str, text: str) -> int:
        node_type, _ = self.engine.store.get_node(source_id)
        if node_type.value != "source":
            raise ValueError("source_id must refer to a source")
        return self.corpus.add_text(source_id, text)

    def index_source_file(self, source_id: str, path: str | Path) -> int:
        node_type, _ = self.engine.store.get_node(source_id)
        if node_type.value != "source":
            raise ValueError("source_id must refer to a source")
        return self.corpus.add_file(source_id, path)

    def retrieve(self, query: str, *, limit: int = 12) -> list[RetrievedCandidate]:
        out: list[RetrievedCandidate] = []
        for hit in self.corpus.search(query, limit=limit):
            findings = scan_retrieved_text(hit.chunk.text)
            out.append(
                RetrievedCandidate(
                    passage=EvidencePassage(
                        source_id=hit.chunk.source_id,
                        locator=hit.chunk.locator,
                        text=hit.chunk.text,
                        metadata={"chunk_id": hit.chunk.chunk_id, "digest": hit.chunk.digest},
                    ),
                    retrieval_score=hit.score,
                    injection_findings=len(findings),
                )
            )
        return out

    def verify_and_record(
        self,
        claim: str,
        candidates: list[RetrievedCandidate],
        verifier: ClaimVerifier,
    ) -> list[EvidenceRecord]:
        records: list[EvidenceRecord] = []
        for candidate in candidates:
            decision = verifier.verify(claim, candidate.passage)
            verification = EvidenceVerification(
                existence=True,
                locator=decision.locator_present,
                entailment=decision.entailment >= 0.55 and decision.label.value == "supports",
                scope_match=decision.scope_match >= 0.55,
                numerical_agreement=decision.numerical_agreement,
                checked_by=decision.verifier,
            )
            record = self.engine.add_evidence(
                source_id=candidate.passage.source_id,
                locator=candidate.passage.locator,
                excerpt=candidate.passage.text,
                summary=decision.rationale,
                relevance=max(0.0, min(1.0, decision.relevance)),
                support=(
                    1.0
                    if decision.label.value == "supports"
                    else -1.0
                    if decision.label.value == "contradicts"
                    else 0.0
                ),
                verification=verification,
            )
            records.append(record)
        return records

    async def verify_and_record_panel(
        self,
        claim: str,
        candidates: list[RetrievedCandidate],
        panel: IndependentVerificationPanel,
    ) -> list[tuple[EvidenceRecord, VerificationPanelResult]]:
        """Run independent cross-family semantic verification and persist conservative decisions."""
        out: list[tuple[EvidenceRecord, VerificationPanelResult]] = []
        for candidate in candidates:
            result = await panel.verify(claim, candidate.passage)
            decision = result.final
            verification = EvidenceVerification(
                existence=True,
                locator=decision.locator_present,
                entailment=decision.entailment >= 0.55 and decision.label.value == "supports",
                scope_match=decision.scope_match >= 0.55,
                numerical_agreement=decision.numerical_agreement,
                checked_by=decision.verifier,
            )
            record = self.engine.add_evidence(
                source_id=candidate.passage.source_id,
                locator=candidate.passage.locator,
                excerpt=candidate.passage.text,
                summary=decision.rationale,
                relevance=decision.relevance,
                support=(
                    1.0
                    if decision.label.value == "supports"
                    else -1.0
                    if decision.label.value == "contradicts"
                    else 0.0
                ),
                verification=verification,
            )
            out.append((record, result))
        return out
