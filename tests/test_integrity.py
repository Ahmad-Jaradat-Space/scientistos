from scientistos.engine import ResearchEngine
from scientistos.models import EvidenceLevel, EvidenceVerification, SourceRecord
from scientistos.modules.integrity import audit_research_graph


def test_integrity_blocks_retracted_supporting_source(tmp_path):
    e = ResearchEngine(tmp_path / "g.db")
    src = e.add_source(SourceRecord(title="bad", retraction_status="retracted"))
    ev = e.add_evidence(
        src.id,
        "p1",
        "x",
        "x",
        1,
        1,
        verification=EvidenceVerification(
            existence=True, locator=True, entailment=True, scope_match=True, checked_by="test"
        ),
    )
    e.register_claim("x", level=EvidenceLevel.E1, confidence=0.7, evidence_ids=[ev.id])
    report = audit_research_graph(e.store)
    assert not report.passed
    assert any(f.category == "retraction" for f in report.blocking)
