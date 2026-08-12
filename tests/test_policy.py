from scientistos.models import ClaimRecord, EvidenceLevel
from scientistos.policy import ClaimPolicy, derive_evidence_level


def test_evidence_ladder():
    assert derive_evidence_level() == EvidenceLevel.E0
    assert derive_evidence_level(literature_verified=True) == EvidenceLevel.E1
    assert derive_evidence_level(internal_result=True) == EvidenceLevel.E2
    assert derive_evidence_level(statistical_support=True) == EvidenceLevel.E3
    assert derive_evidence_level(reproduced=True) == EvidenceLevel.E4
    assert derive_evidence_level(independently_corroborated=True) == EvidenceLevel.E5


def test_writer_blocks_unsupported_claim():
    claim = ClaimRecord(statement="X", level=EvidenceLevel.E0, confidence=0.5)
    assert not ClaimPolicy().can_write_as_fact(claim)
