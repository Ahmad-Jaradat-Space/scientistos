from scientistos.engine import ResearchEngine
from scientistos.models import EvidenceLevel, EvidenceVerification, SourceRecord
from scientistos.modules.context import materialize_context


def test_context_materializer_collects_graph_neighborhood(tmp_path):
    e = ResearchEngine(tmp_path / "g.db")
    src = e.add_source(SourceRecord(title="p"))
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
    claim = e.register_claim("x", level=EvidenceLevel.E1, confidence=0.8, evidence_ids=[ev.id])
    packet = materialize_context(e.store, [claim.id], max_depth=2, token_budget=2000)
    assert claim.id in packet.node_ids
    assert ev.id in packet.node_ids
    assert src.id in packet.node_ids
    assert packet.estimated_tokens <= 2000
