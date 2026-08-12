from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:16]}"


class NodeType(StrEnum):
    RESEARCH_QUESTION = "research_question"
    SOURCE = "source"
    EVIDENCE = "evidence"
    HYPOTHESIS = "hypothesis"
    ASSUMPTION = "assumption"
    EXPERIMENT = "experiment"
    RUN_MANIFEST = "run_manifest"
    RESULT = "result"
    REPRODUCTION = "reproduction"
    CLAIM = "claim"
    FIGURE = "figure"
    AUDIT = "audit"
    DECISION = "decision"
    MANUSCRIPT_SECTION = "manuscript_section"


class RelationType(StrEnum):
    MOTIVATES = "motivates"
    INFORMED_BY = "informed_by"
    SUPPORTS = "supports"
    OPPOSES = "opposes"
    TESTED_BY = "tested_by"
    EXECUTED_AS = "executed_as"
    PRODUCES = "produces"
    DEPENDS_ON = "depends_on"
    VISUALIZED_BY = "visualized_by"
    APPEARS_IN = "appears_in"
    CHALLENGED_BY = "challenged_by"
    REPRODUCES = "reproduces"
    CORROBORATES = "corroborates"
    DERIVED_FROM = "derived_from"
    APPROVES = "approves"


class EvidenceLevel(StrEnum):
    E0 = "E0"
    E1 = "E1"
    E2 = "E2"
    E3 = "E3"
    E4 = "E4"
    E5 = "E5"

    @property
    def rank(self) -> int:
        return int(self.value[1])


class BaseNode(BaseModel):
    id: str
    created_at: datetime = Field(default_factory=utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchQuestion(BaseNode):
    id: str = Field(default_factory=lambda: new_id("rq"))
    question: str
    scope: str | None = None
    success_criteria: list[str] = Field(default_factory=list)


class SourceRecord(BaseNode):
    id: str = Field(default_factory=lambda: new_id("src"))
    title: str
    doi: str | None = None
    url: str | None = None
    year: int | None = None
    publication_date: str | None = None
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    venue: str | None = None
    citation_count: int | None = None
    open_access_url: str | None = None
    provider: str | None = None
    provider_id: str | None = None
    retraction_status: str = "unknown"


class EvidenceVerification(BaseModel):
    existence: bool = False
    locator: bool = False
    entailment: bool = False
    scope_match: bool = False
    numerical_agreement: bool | None = None
    checked_by: str = "unverified"

    @property
    def minimum_pass(self) -> bool:
        return self.existence and self.locator and self.entailment and self.scope_match


class EvidenceRecord(BaseNode):
    id: str = Field(default_factory=lambda: new_id("ev"))
    source_id: str
    locator: str
    excerpt_hash: str
    summary: str
    relevance: float = Field(ge=0, le=1)
    support: float = Field(ge=-1, le=1, description="-1 contradicts, +1 supports")
    verification: EvidenceVerification = Field(default_factory=EvidenceVerification)


class HypothesisStatus(StrEnum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    REJECTED = "rejected"
    SUPPORTED = "supported"


class Hypothesis(BaseNode):
    id: str = Field(default_factory=lambda: new_id("hyp"))
    statement: str
    rationale: str = ""
    predictions: list[str] = Field(default_factory=list)
    status: HypothesisStatus = HypothesisStatus.CANDIDATE
    plausibility: float | None = Field(default=None, ge=0, le=1)
    novelty: float | None = Field(default=None, ge=0, le=1)
    testability: float | None = Field(default=None, ge=0, le=1)
    failure_conditions: list[str] = Field(default_factory=list)


class Assumption(BaseNode):
    id: str = Field(default_factory=lambda: new_id("asm"))
    statement: str
    testable: bool = True
    sensitivity_required: bool = True


class ExperimentSpec(BaseNode):
    id: str = Field(default_factory=lambda: new_id("exp"))
    title: str
    hypothesis_id: str
    design: str
    inputs: list[str] = Field(default_factory=list)
    code_entrypoint: str | None = None
    command: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    threats_to_validity: list[str] = Field(default_factory=list)
    preregistration_hash: str | None = None


class ResultRecord(BaseNode):
    id: str = Field(default_factory=lambda: new_id("res"))
    experiment_id: str
    run_manifest_id: str | None = None
    statement: str
    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    uncertainty: dict[str, Any] = Field(default_factory=dict)
    artifact_digests: dict[str, str] = Field(default_factory=dict)


class ReproductionRecord(BaseNode):
    id: str = Field(default_factory=lambda: new_id("rep"))
    original_result_id: str
    reproduced_result_id: str
    independent_implementation: bool
    independent_environment: bool
    comparator: str
    tolerance: str
    passed: bool


class ClaimType(StrEnum):
    DESCRIPTIVE = "descriptive"
    ASSOCIATIONAL = "associational"
    CAUSAL = "causal"
    METHODOLOGICAL = "methodological"
    THEORETICAL = "theoretical"


class ClaimRecord(BaseNode):
    id: str = Field(default_factory=lambda: new_id("clm"))
    statement: str
    claim_type: ClaimType = ClaimType.DESCRIPTIVE
    level: EvidenceLevel = EvidenceLevel.E0
    confidence: float = Field(ge=0, le=1)
    evidence_ids: list[str] = Field(default_factory=list)
    result_ids: list[str] = Field(default_factory=list)
    assumption_ids: list[str] = Field(default_factory=list)
    qualifiers: list[str] = Field(default_factory=list)


class AuditSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    BLOCKING = "blocking"


class AuditFinding(BaseModel):
    category: str
    severity: AuditSeverity
    description: str
    suggested_test: str | None = None


class AuditRecord(BaseNode):
    id: str = Field(default_factory=lambda: new_id("aud"))
    target_id: str
    findings: list[AuditFinding] = Field(default_factory=list)
    passed: bool = False
    auditor: str = "auditor"


class HumanDecision(BaseNode):
    id: str = Field(default_factory=lambda: new_id("dec"))
    target_id: str
    action: str
    rationale: str
    actor: str = "human"


class RunManifest(BaseNode):
    id: str = Field(default_factory=lambda: new_id("run"))
    experiment_id: str
    command: list[str]
    code_digest: str
    input_digests: dict[str, str]
    environment_digest: str
    started_at: datetime
    completed_at: datetime
    exit_code: int
    stdout_digest: str
    stderr_digest: str
    output_digests: dict[str, str]
    sandbox: str


class FigureSpec(BaseNode):
    id: str = Field(default_factory=lambda: new_id("fig"))
    purpose: str
    claim_ids: list[str]
    data_result_ids: list[str]
    figure_type: str
    required_statistics: list[str] = Field(default_factory=list)
    accessibility: dict[str, bool] = Field(
        default_factory=lambda: {"grayscale_safe": True, "colorblind_safe": True}
    )
    caption_requirements: list[str] = Field(default_factory=list)
