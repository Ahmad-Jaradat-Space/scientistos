from scientistos.modules.physical_experiments import (
    InstrumentAction,
    PhysicalExecutionAuthorization,
    PhysicalExperimentPlan,
    PhysicalRiskClass,
    validate_physical_execution,
)


def _plan() -> PhysicalExperimentPlan:
    return PhysicalExperimentPlan(
        experiment_id="PX1",
        objective="align a benign optical stage",
        actions=(
            InstrumentAction(
                action_id="a1",
                instrument="stage",
                operation="move",
                parameters={"delta_mm": 0.1},
                expected_observation="alignment metric improves",
                rationale="small bounded adjustment",
            ),
        ),
        risk_class=PhysicalRiskClass.BENIGN_ACTUATION,
        stop_conditions=("alignment score stops improving",),
        safety_constraints=("travel remains within configured device envelope",),
    )


def test_actuation_requires_matching_authorization():
    plan = _plan()
    assert (
        "actuation requires explicit external human authorization"
        in validate_physical_execution(plan, None)
    )
    bad = PhysicalExecutionAuthorization(
        plan_digest="wrong",
        approved_by="operator",
        approved_action_ids=("a1",),
    )
    assert (
        "authorization does not match frozen physical experiment plan"
        in validate_physical_execution(plan, bad)
    )
    good = PhysicalExecutionAuthorization(
        plan_digest=plan.digest,
        approved_by="operator",
        approved_action_ids=("a1",),
    )
    assert validate_physical_execution(plan, good) == ()


def test_hazardous_actuation_is_outside_core_scope():
    plan = PhysicalExperimentPlan(
        experiment_id="PX2",
        objective="regulated operation",
        actions=(InstrumentAction("a1", "device", "move", {}, "observation", "test"),),
        risk_class=PhysicalRiskClass.HAZARDOUS_OR_REGULATED,
        stop_conditions=("stop",),
        safety_constraints=("external review",),
    )
    auth = PhysicalExecutionAuthorization(plan.digest, "operator", ("a1",), "review-1")
    assert any("outside ScientistOS core" in x for x in validate_physical_execution(plan, auth))
