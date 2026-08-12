from scientistos.models import ClaimRecord, EvidenceLevel
from scientistos.modules.writing import render_claim


def test_missing_evidence_placeholder():
    rendered = render_claim(
        ClaimRecord(statement="X causes Y", level=EvidenceLevel.E0, confidence=0.3)
    )
    assert not rendered.allowed
    assert "MISSING EVIDENCE" in rendered.text
