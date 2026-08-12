from scientistos.engine import ResearchEngine
from scientistos.models import EvidenceLevel, EvidenceVerification, FigureSpec, SourceRecord


def test_assumption_impact_reaches_claim_and_figure(tmp_path):
    engine = ResearchEngine(tmp_path / "r.db")
    rq = engine.start("Q?")
    h = engine.register_hypothesis(rq.id, "H", ["P"])
    asm = engine.add_assumption(h.id, "A")
    source = engine.add_source(SourceRecord(title="P"))
    ev = engine.add_evidence(
        source.id,
        "p1",
        "e",
        "e",
        1.0,
        1.0,
        verification=EvidenceVerification(
            existence=True, locator=True, entailment=True, scope_match=True
        ),
    )
    claim = engine.register_claim(
        "C", level=EvidenceLevel.E1, confidence=0.8, evidence_ids=[ev.id], assumption_ids=[asm.id]
    )
    fig = engine.register_figure(
        FigureSpec(
            purpose="show C",
            claim_ids=[claim.id],
            data_result_ids=[],
            figure_type="conceptual",
            caption_requirements=["state evidence basis"],
        )
    )
    impacted = {row["id"] for row in engine.impact(asm.id)}
    assert claim.id in impacted
    assert fig.id in impacted
