from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..models import EvidenceLevel, EvidenceVerification, FigureSpec, NodeType
from ..store import GraphStore
from .visualization import audit_figure_spec


class IntegritySeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    BLOCKING = "blocking"


@dataclass(frozen=True)
class IntegrityFinding:
    severity: IntegritySeverity
    category: str
    node_id: str
    message: str


@dataclass(frozen=True)
class IntegrityReport:
    findings: tuple[IntegrityFinding, ...]
    event_chain_valid: bool
    graph_digest: str

    @property
    def passed(self) -> bool:
        return self.event_chain_valid and not any(
            f.severity == IntegritySeverity.BLOCKING for f in self.findings
        )

    @property
    def blocking(self) -> tuple[IntegrityFinding, ...]:
        return tuple(f for f in self.findings if f.severity == IntegritySeverity.BLOCKING)


def audit_research_graph(store: GraphStore) -> IntegrityReport:
    findings: list[IntegrityFinding] = []
    chain_ok, chain_error = store.verify_event_chain()
    if not chain_ok:
        findings.append(
            IntegrityFinding(
                IntegritySeverity.BLOCKING,
                "provenance",
                "event-chain",
                chain_error or "invalid chain",
            )
        )

    nodes = {row["id"]: row for row in store.list_nodes()}
    for node_id, row in nodes.items():
        node_type = row["node_type"]
        payload = row["payload"]
        if node_type == NodeType.CLAIM.value:
            _audit_claim(store, node_id, payload, nodes, findings)
        elif node_type == NodeType.FIGURE.value:
            spec = FigureSpec.model_validate(payload)
            audit = audit_figure_spec(spec)
            for issue in audit.issues:
                findings.append(
                    IntegrityFinding(IntegritySeverity.BLOCKING, "figure", node_id, issue)
                )
        elif node_type == NodeType.RUN_MANIFEST.value:
            if int(payload.get("exit_code", 1)) != 0:
                findings.append(
                    IntegrityFinding(
                        IntegritySeverity.WARNING,
                        "execution",
                        node_id,
                        "run manifest records non-zero exit code",
                    )
                )
            if not payload.get("code_digest") or not payload.get("environment_digest"):
                findings.append(
                    IntegrityFinding(
                        IntegritySeverity.BLOCKING,
                        "reproducibility",
                        node_id,
                        "run manifest is missing code/environment digest",
                    )
                )
    return IntegrityReport(tuple(findings), chain_ok, store.graph_digest())


def _audit_claim(
    store: GraphStore,
    node_id: str,
    payload: dict[str, object],
    nodes: dict[str, dict[str, object]],
    findings: list[IntegrityFinding],
) -> None:
    level = EvidenceLevel(str(payload.get("level", "E0")))
    evidence_ids = list(payload.get("evidence_ids") or [])
    result_ids = list(payload.get("result_ids") or [])
    qualifiers = [str(x) for x in (payload.get("qualifiers") or [])]
    if level.rank >= 1 and not (evidence_ids or result_ids):
        findings.append(
            IntegrityFinding(
                IntegritySeverity.BLOCKING,
                "claim",
                node_id,
                "E1+ claim has no evidence or result lineage",
            )
        )
    for ev_id in evidence_ids:
        ev = nodes.get(str(ev_id))
        if not ev or ev["node_type"] != NodeType.EVIDENCE.value:
            findings.append(
                IntegrityFinding(
                    IntegritySeverity.BLOCKING,
                    "evidence",
                    node_id,
                    f"missing evidence node {ev_id}",
                )
            )
            continue
        verification = EvidenceVerification.model_validate(ev["payload"]["verification"])
        if not verification.minimum_pass:
            findings.append(
                IntegrityFinding(
                    IntegritySeverity.BLOCKING,
                    "evidence",
                    node_id,
                    f"evidence {ev_id} is not fully verified",
                )
            )
        src_id = str(ev["payload"].get("source_id"))
        src = nodes.get(src_id)
        if src and src["node_type"] == NodeType.SOURCE.value:
            status = str(src["payload"].get("retraction_status", "unknown")).lower()
            if status == "retracted":
                findings.append(
                    IntegrityFinding(
                        IntegritySeverity.BLOCKING,
                        "retraction",
                        node_id,
                        f"supporting source {src_id} is retracted",
                    )
                )
    if level.rank >= 3:
        for result_id in result_ids:
            result = nodes.get(str(result_id))
            if not result or result["node_type"] != NodeType.RESULT.value:
                findings.append(
                    IntegrityFinding(
                        IntegritySeverity.BLOCKING, "result", node_id, f"missing result {result_id}"
                    )
                )
            elif not result["payload"].get("uncertainty"):
                findings.append(
                    IntegrityFinding(
                        IntegritySeverity.BLOCKING,
                        "uncertainty",
                        node_id,
                        f"E3+ claim result {result_id} has no uncertainty",
                    )
                )
    opposing = store.incoming(node_id)
    has_opposition = any(edge["relation"] == "opposes" for edge in opposing)
    if has_opposition and not qualifiers:
        findings.append(
            IntegrityFinding(
                IntegritySeverity.WARNING,
                "counter_evidence",
                node_id,
                "claim has recorded opposing evidence but no explicit qualifier",
            )
        )
