from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from .models import (
    Assumption,
    AuditRecord,
    ClaimRecord,
    ClaimType,
    EvidenceLevel,
    EvidenceRecord,
    EvidenceVerification,
    ExperimentSpec,
    FigureSpec,
    HumanDecision,
    Hypothesis,
    NodeType,
    RelationType,
    ReproductionRecord,
    ResearchQuestion,
    ResultRecord,
    RunManifest,
    SourceRecord,
)
from .modules.reproducibility import environment_fingerprint, sha256_file, sha256_text, tree_digest
from .sandbox.base import Sandbox
from .store import GraphStore


class ResearchEngine:
    """Scientific state machine around an immutable research knowledge graph."""

    EXECUTION_APPROVAL = "approve_experiment_execution"

    def __init__(self, db_path: str | Path):
        self.store = GraphStore(db_path)

    def start(self, question: str, *, scope: str | None = None) -> ResearchQuestion:
        node = ResearchQuestion(question=question, scope=scope)
        self.store.put_node(NodeType.RESEARCH_QUESTION, node)
        return node

    def add_source(self, source: SourceRecord) -> SourceRecord:
        self.store.put_node(NodeType.SOURCE, source)
        return source

    def add_evidence(
        self,
        source_id: str,
        locator: str,
        excerpt: str,
        summary: str,
        relevance: float,
        support: float,
        *,
        verification: EvidenceVerification | None = None,
    ) -> EvidenceRecord:
        self.store.get_node(source_id)
        evidence = EvidenceRecord(
            source_id=source_id,
            locator=locator,
            excerpt_hash=hashlib.sha256(excerpt.encode()).hexdigest(),
            summary=summary,
            relevance=relevance,
            support=support,
            verification=verification or EvidenceVerification(),
        )
        self.store.put_node(NodeType.EVIDENCE, evidence)
        self.store.add_edge(evidence.id, RelationType.DERIVED_FROM, source_id)
        return evidence

    def register_hypothesis(
        self, rq_id: str, statement: str, predictions: list[str], rationale: str = ""
    ) -> Hypothesis:
        self.store.get_node(rq_id)
        hypothesis = Hypothesis(statement=statement, predictions=predictions, rationale=rationale)
        self.store.put_node(NodeType.HYPOTHESIS, hypothesis)
        self.store.add_edge(rq_id, RelationType.MOTIVATES, hypothesis.id)
        return hypothesis

    def add_assumption(self, target_id: str, statement: str) -> Assumption:
        self.store.get_node(target_id)
        assumption = Assumption(statement=statement)
        self.store.put_node(NodeType.ASSUMPTION, assumption)
        self.store.add_edge(target_id, RelationType.DEPENDS_ON, assumption.id)
        return assumption

    def register_experiment(self, experiment: ExperimentSpec) -> ExperimentSpec:
        self.store.get_node(experiment.hypothesis_id)
        self.store.put_node(NodeType.EXPERIMENT, experiment)
        self.store.add_edge(experiment.hypothesis_id, RelationType.TESTED_BY, experiment.id)
        return experiment

    def approve(
        self, target_id: str, action: str, rationale: str, actor: str = "human"
    ) -> HumanDecision:
        self.store.get_node(target_id)
        decision = HumanDecision(
            target_id=target_id, action=action, rationale=rationale, actor=actor
        )
        self.store.put_node(NodeType.DECISION, decision)
        self.store.add_edge(decision.id, RelationType.APPROVES, target_id, {"action": action})
        return decision

    def _has_approval(self, target_id: str, action: str) -> bool:
        for incoming in self.store.incoming(target_id, RelationType.APPROVES):
            _, payload = self.store.get_node(incoming["src"])
            if payload.get("action") == action and payload.get("actor") == "human":
                return True
        return False

    def execute_experiment(
        self,
        experiment_id: str,
        *,
        workspace: str | Path,
        sandbox: Sandbox,
        timeout_seconds: int = 900,
    ) -> RunManifest:
        node_type, payload = self.store.get_node(experiment_id)
        if node_type != NodeType.EXPERIMENT:
            raise ValueError(f"{experiment_id} is not an experiment")
        experiment = ExperimentSpec.model_validate(payload)
        if not self._has_approval(experiment_id, self.EXECUTION_APPROVAL):
            raise PermissionError("experiment execution requires an explicit human approval node")
        if not experiment.command:
            raise ValueError("experiment command is empty")
        workspace = Path(workspace).resolve()
        input_digests: dict[str, str] = {}
        for item in experiment.inputs:
            path = (workspace / item).resolve()
            if not path.is_relative_to(workspace) or not path.is_file():
                raise ValueError(f"invalid or missing experiment input: {item}")
            input_digests[item] = sha256_file(path)
        code_digest = tree_digest(workspace)
        env_digest = environment_fingerprint()
        started = datetime.now(UTC)
        execution = sandbox.run(experiment.command, workspace, timeout_seconds=timeout_seconds)
        completed = datetime.now(UTC)
        output_digests: dict[str, str] = {}
        for item in experiment.expected_outputs:
            path = (workspace / item).resolve()
            if path.is_relative_to(workspace) and path.is_file():
                output_digests[item] = sha256_file(path)
        manifest = RunManifest(
            experiment_id=experiment_id,
            command=experiment.command,
            code_digest=code_digest,
            input_digests=input_digests,
            environment_digest=env_digest,
            started_at=started,
            completed_at=completed,
            exit_code=execution.exit_code,
            stdout_digest=sha256_text(execution.stdout),
            stderr_digest=sha256_text(execution.stderr),
            output_digests=output_digests,
            sandbox=execution.sandbox,
        )
        self.store.put_node(NodeType.RUN_MANIFEST, manifest)
        self.store.add_edge(experiment_id, RelationType.EXECUTED_AS, manifest.id)
        return manifest

    def record_result(self, result: ResultRecord) -> ResultRecord:
        self.store.get_node(result.experiment_id)
        if result.run_manifest_id:
            node_type, _ = self.store.get_node(result.run_manifest_id)
            if node_type != NodeType.RUN_MANIFEST:
                raise ValueError("run_manifest_id must reference a RunManifest")
        self.store.put_node(NodeType.RESULT, result)
        self.store.add_edge(result.experiment_id, RelationType.PRODUCES, result.id)
        if result.run_manifest_id:
            self.store.add_edge(result.id, RelationType.DERIVED_FROM, result.run_manifest_id)
        return result

    def record_reproduction(self, reproduction: ReproductionRecord) -> ReproductionRecord:
        for result_id in (reproduction.original_result_id, reproduction.reproduced_result_id):
            node_type, _ = self.store.get_node(result_id)
            if node_type != NodeType.RESULT:
                raise ValueError("reproduction records must reference results")
        self.store.put_node(NodeType.REPRODUCTION, reproduction)
        self.store.add_edge(
            reproduction.reproduced_result_id,
            RelationType.REPRODUCES,
            reproduction.original_result_id,
        )
        self.store.add_edge(
            reproduction.id, RelationType.DERIVED_FROM, reproduction.reproduced_result_id
        )
        return reproduction

    def _result_has_passing_reproduction(self, result_id: str) -> bool:
        for node in self.store.list_nodes(NodeType.REPRODUCTION):
            payload = node["payload"]
            if (
                payload["original_result_id"] == result_id
                and payload["passed"]
                and (payload["independent_implementation"] or payload["independent_environment"])
            ):
                return True
        return False

    def _validate_claim_evidence(
        self,
        level: EvidenceLevel,
        claim_type: ClaimType,
        evidence_ids: list[str],
        result_ids: list[str],
    ) -> None:
        if level.rank >= EvidenceLevel.E1.rank and not (evidence_ids or result_ids):
            raise ValueError("E1+ claims require evidence or results")
        if claim_type == ClaimType.CAUSAL and level.rank < EvidenceLevel.E4.rank:
            raise ValueError("causal claims require E4+ evidence")
        for evidence_id in evidence_ids:
            node_type, payload = self.store.get_node(evidence_id)
            if node_type != NodeType.EVIDENCE:
                raise ValueError("evidence_ids must reference EvidenceRecord nodes")
            if level.rank >= EvidenceLevel.E1.rank:
                verification = EvidenceVerification.model_validate(payload["verification"])
                if not verification.minimum_pass:
                    raise ValueError(
                        "E1+ literature evidence requires existence+locator+entailment+scope verification"
                    )
        if level.rank >= EvidenceLevel.E2.rank and not result_ids:
            raise ValueError("E2+ empirical claims require result_ids")
        result_payloads: list[dict[str, object]] = []
        for result_id in result_ids:
            node_type, payload = self.store.get_node(result_id)
            if node_type != NodeType.RESULT:
                raise ValueError("result_ids must reference ResultRecord nodes")
            result_payloads.append(payload)
        if level.rank >= EvidenceLevel.E3.rank and not any(
            bool(p.get("uncertainty")) for p in result_payloads
        ):
            raise ValueError("E3+ claims require an explicit uncertainty record")
        if level.rank >= EvidenceLevel.E4.rank:
            unreproduced = [
                rid for rid in result_ids if not self._result_has_passing_reproduction(rid)
            ]
            if unreproduced:
                raise ValueError(
                    f"E4+ claims require every supporting result to have a passing independent reproduction: {unreproduced}"
                )
        if level == EvidenceLevel.E5:
            experiments = {str(p["experiment_id"]) for p in result_payloads}
            if len(experiments) < 2:
                raise ValueError(
                    "E5 claims require corroboration from at least two distinct experiments"
                )

    def register_claim(
        self,
        statement: str,
        *,
        level: EvidenceLevel,
        confidence: float,
        claim_type: ClaimType = ClaimType.DESCRIPTIVE,
        evidence_ids: list[str] | None = None,
        result_ids: list[str] | None = None,
        assumption_ids: list[str] | None = None,
        qualifiers: list[str] | None = None,
    ) -> ClaimRecord:
        evidence_ids = evidence_ids or []
        result_ids = result_ids or []
        assumption_ids = assumption_ids or []
        for node_id in assumption_ids:
            self.store.get_node(node_id)
        self._validate_claim_evidence(level, claim_type, evidence_ids, result_ids)
        claim = ClaimRecord(
            statement=statement,
            claim_type=claim_type,
            level=level,
            confidence=confidence,
            evidence_ids=evidence_ids,
            result_ids=result_ids,
            assumption_ids=assumption_ids,
            qualifiers=qualifiers or [],
        )
        self.store.put_node(NodeType.CLAIM, claim)
        for evidence_id in evidence_ids:
            _, evidence_payload = self.store.get_node(evidence_id)
            relation = (
                RelationType.OPPOSES
                if float(evidence_payload.get("support", 0.0)) < 0
                else RelationType.SUPPORTS
            )
            self.store.add_edge(evidence_id, relation, claim.id)
        for result_id in result_ids:
            self.store.add_edge(result_id, RelationType.SUPPORTS, claim.id)
        for assumption_id in assumption_ids:
            self.store.add_edge(claim.id, RelationType.DEPENDS_ON, assumption_id)
        return claim

    def record_audit(self, audit: AuditRecord) -> AuditRecord:
        self.store.get_node(audit.target_id)
        self.store.put_node(NodeType.AUDIT, audit)
        self.store.add_edge(audit.target_id, RelationType.CHALLENGED_BY, audit.id)
        return audit

    def register_figure(self, figure: FigureSpec) -> FigureSpec:
        for claim_id in figure.claim_ids:
            self.store.get_node(claim_id)
        for result_id in figure.data_result_ids:
            self.store.get_node(result_id)
        self.store.put_node(NodeType.FIGURE, figure)
        for claim_id in figure.claim_ids:
            self.store.add_edge(claim_id, RelationType.VISUALIZED_BY, figure.id)
        for result_id in figure.data_result_ids:
            self.store.add_edge(figure.id, RelationType.DERIVED_FROM, result_id)
        return figure

    def impact(self, node_id: str, max_depth: int = 8) -> list[dict[str, str | int]]:
        """Return downstream nodes whose scientific validity may depend on node_id."""
        self.store.get_node(node_id)
        queue: list[tuple[str, int]] = [(node_id, 0)]
        seen = {node_id}
        out: list[dict[str, str | int]] = []
        dependency_relations = {
            RelationType.SUPPORTS.value,
            RelationType.PRODUCES.value,
            RelationType.DERIVED_FROM.value,
            RelationType.DEPENDS_ON.value,
            RelationType.VISUALIZED_BY.value,
            RelationType.APPEARS_IN.value,
        }
        while queue:
            current, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for edge in self.store.neighbors(current):
                if edge["relation"] not in dependency_relations:
                    continue
                nxt = str(edge["dst"])
                if nxt in seen:
                    continue
                seen.add(nxt)
                out.append({"id": nxt, "via": str(edge["relation"]), "depth": depth + 1})
                queue.append((nxt, depth + 1))
            for edge in self.store.incoming(current):
                # Claims point to assumptions. If an assumption fails, its incoming dependents are impacted.
                if edge["relation"] != RelationType.DEPENDS_ON.value:
                    continue
                nxt = str(edge["src"])
                if nxt in seen:
                    continue
                seen.add(nxt)
                out.append({"id": nxt, "via": "depended_on_by", "depth": depth + 1})
                queue.append((nxt, depth + 1))
        return out
