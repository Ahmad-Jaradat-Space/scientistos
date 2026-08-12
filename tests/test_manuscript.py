from scientistos.engine import ResearchEngine
from scientistos.models import EvidenceLevel, EvidenceVerification, SourceRecord
from scientistos.modules.manuscript import GraphManuscriptRenderer


def test_manuscript_renderer_uses_graph_citation_anchors(tmp_path):
    e = ResearchEngine(tmp_path / "g.db")
    src = e.add_source(SourceRecord(title="paper"))
    ev = e.add_evidence(
        src.id,
        "page 4",
        "x",
        "x",
        1,
        1,
        verification=EvidenceVerification(
            existence=True, locator=True, entailment=True, scope_match=True, checked_by="test"
        ),
    )
    claim = e.register_claim(
        "X is reported", level=EvidenceLevel.E1, confidence=0.8, evidence_ids=[ev.id]
    )
    rendered = GraphManuscriptRenderer(e.store).render_section("Results", [claim.id])
    md = rendered.to_markdown()
    assert src.id in md
    assert "page 4" in md
    assert not rendered.blocked_claims
