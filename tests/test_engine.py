import pytest

from scientistos.engine import ResearchEngine
from scientistos.models import (
    ClaimType,
    EvidenceLevel,
    EvidenceVerification,
    ExperimentSpec,
    ReproductionRecord,
    ResultRecord,
    SourceRecord,
)
from scientistos.sandbox.dryrun import DryRunSandbox


def verified_evidence(engine: ResearchEngine):
    source = engine.add_source(SourceRecord(title="P"))
    return engine.add_evidence(
        source.id,
        "p1",
        "x",
        "x",
        0.8,
        0.9,
        verification=EvidenceVerification(
            existence=True, locator=True, entailment=True, scope_match=True, checked_by="test"
        ),
    )


def test_claim_requires_evidence(tmp_path):
    engine = ResearchEngine(tmp_path / "research.db")
    engine.start("Q?")
    with pytest.raises(ValueError):
        engine.register_claim("unsupported", level=EvidenceLevel.E1, confidence=0.5)


def test_e1_claim_requires_verified_evidence(tmp_path):
    engine = ResearchEngine(tmp_path / "research.db")
    engine.start("Q?")
    source = engine.add_source(SourceRecord(title="P"))
    ev = engine.add_evidence(source.id, "p1", "x", "x", 0.8, 0.9)
    with pytest.raises(ValueError):
        engine.register_claim(
            "supported?", level=EvidenceLevel.E1, confidence=0.8, evidence_ids=[ev.id]
        )
    ev2 = verified_evidence(engine)
    claim = engine.register_claim(
        "supported", level=EvidenceLevel.E1, confidence=0.8, evidence_ids=[ev2.id]
    )
    assert claim.evidence_ids == [ev2.id]


def test_e4_requires_independent_reproduction(tmp_path):
    engine = ResearchEngine(tmp_path / "research.db")
    rq = engine.start("Q?")
    hyp = engine.register_hypothesis(rq.id, "H", ["P"])
    exp1 = engine.register_experiment(
        ExperimentSpec(title="E1", hypothesis_id=hyp.id, design="test")
    )
    exp2 = engine.register_experiment(
        ExperimentSpec(title="E2", hypothesis_id=hyp.id, design="replicate")
    )
    r1 = engine.record_result(
        ResultRecord(experiment_id=exp1.id, statement="R", uncertainty={"ci": [1, 2]})
    )
    r2 = engine.record_result(
        ResultRecord(experiment_id=exp2.id, statement="R2", uncertainty={"ci": [1, 2]})
    )
    with pytest.raises(ValueError):
        engine.register_claim("C", level=EvidenceLevel.E4, confidence=0.9, result_ids=[r1.id])
    engine.record_reproduction(
        ReproductionRecord(
            original_result_id=r1.id,
            reproduced_result_id=r2.id,
            independent_implementation=True,
            independent_environment=True,
            comparator="absolute difference",
            tolerance="<= 0.01",
            passed=True,
        )
    )
    claim = engine.register_claim("C", level=EvidenceLevel.E4, confidence=0.9, result_ids=[r1.id])
    assert claim.level == EvidenceLevel.E4


def test_causal_claim_needs_e4(tmp_path):
    engine = ResearchEngine(tmp_path / "research.db")
    engine.start("Q?")
    ev = verified_evidence(engine)
    with pytest.raises(ValueError):
        engine.register_claim(
            "X causes Y",
            level=EvidenceLevel.E1,
            confidence=0.5,
            claim_type=ClaimType.CAUSAL,
            evidence_ids=[ev.id],
        )


def test_execution_requires_human_gate(tmp_path):
    engine = ResearchEngine(tmp_path / "research.db")
    rq = engine.start("Q?")
    hyp = engine.register_hypothesis(rq.id, "H", ["P"])
    exp = engine.register_experiment(
        ExperimentSpec(title="E", hypothesis_id=hyp.id, design="test", command=["python", "x.py"])
    )
    with pytest.raises(PermissionError):
        engine.execute_experiment(exp.id, workspace=tmp_path, sandbox=DryRunSandbox())
    engine.approve(exp.id, engine.EXECUTION_APPROVAL, "approved for dry-run test")
    manifest = engine.execute_experiment(exp.id, workspace=tmp_path, sandbox=DryRunSandbox())
    assert manifest.exit_code == 0


def test_negative_evidence_is_recorded_as_opposing(tmp_path):
    engine = ResearchEngine(tmp_path / "research.db")
    source = engine.add_source(SourceRecord(title="Contradictory paper"))
    ev = engine.add_evidence(
        source.id,
        "p2",
        "counter",
        "counter",
        0.9,
        -0.8,
        verification=EvidenceVerification(
            existence=True, locator=True, entailment=True, scope_match=True, checked_by="test"
        ),
    )
    claim = engine.register_claim("C", level=EvidenceLevel.E1, confidence=0.6, evidence_ids=[ev.id])
    edges = engine.store.neighbors(ev.id)
    assert any(e["dst"] == claim.id and e["relation"] == "opposes" for e in edges)
