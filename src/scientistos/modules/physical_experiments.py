from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol


class PhysicalRiskClass(StrEnum):
    OBSERVATIONAL = "observational"
    BENIGN_ACTUATION = "benign_actuation"
    HAZARDOUS_OR_REGULATED = "hazardous_or_regulated"


@dataclass(frozen=True)
class InstrumentAction:
    action_id: str
    instrument: str
    operation: str
    parameters: dict[str, object]
    expected_observation: str
    rationale: str


@dataclass(frozen=True)
class PhysicalExperimentPlan:
    experiment_id: str
    objective: str
    actions: tuple[InstrumentAction, ...]
    risk_class: PhysicalRiskClass
    stop_conditions: tuple[str, ...]
    safety_constraints: tuple[str, ...]
    operator: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {
                "experiment_id": self.experiment_id,
                "objective": self.objective,
                "actions": [a.__dict__ for a in self.actions],
                "risk_class": self.risk_class.value,
                "stop_conditions": self.stop_conditions,
                "safety_constraints": self.safety_constraints,
                "operator": self.operator,
                "metadata": self.metadata,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class PhysicalExecutionAuthorization:
    plan_digest: str
    approved_by: str
    approved_action_ids: tuple[str, ...]
    external_safety_review_ref: str | None = None


@dataclass(frozen=True)
class ObservationReceipt:
    action_id: str
    timestamp: str
    observation: str
    raw_artifact_hashes: tuple[str, ...]
    instrument_state_digest: str | None = None


class InstrumentAdapter(Protocol):
    """External instrument boundary.

    ScientistOS deliberately does not ship generic direct-actuation logic. Implementations live
    outside the core and must apply institution/device-specific authentication and safety controls.
    """

    def observe(self, action: InstrumentAction) -> ObservationReceipt: ...

    def actuate(
        self,
        action: InstrumentAction,
        authorization: PhysicalExecutionAuthorization,
    ) -> ObservationReceipt: ...


def validate_physical_execution(
    plan: PhysicalExperimentPlan,
    authorization: PhysicalExecutionAuthorization | None,
) -> tuple[str, ...]:
    issues: list[str] = []
    if not plan.actions:
        issues.append("physical experiment has no actions")
    if not plan.stop_conditions:
        issues.append("physical experiment has no explicit stop conditions")
    if not plan.safety_constraints:
        issues.append("physical experiment has no explicit safety constraints")
    if plan.risk_class == PhysicalRiskClass.HAZARDOUS_OR_REGULATED:
        issues.append(
            "hazardous or regulated actuation is outside ScientistOS core execution scope"
        )
    if any(
        a.operation.strip().lower() not in {"observe", "inspect", "measure", "read"}
        for a in plan.actions
    ):
        if authorization is None:
            issues.append("actuation requires explicit external human authorization")
        elif authorization.plan_digest != plan.digest:
            issues.append("authorization does not match frozen physical experiment plan")
        elif set(authorization.approved_action_ids) != {a.action_id for a in plan.actions}:
            issues.append("authorization does not cover the complete frozen action set")
    return tuple(issues)
