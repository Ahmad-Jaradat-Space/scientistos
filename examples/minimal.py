from pathlib import Path
from tempfile import TemporaryDirectory

from scientistos.engine import ResearchEngine
from scientistos.models import EvidenceLevel, EvidenceVerification, SourceRecord

with TemporaryDirectory() as tmp:
    engine = ResearchEngine(Path(tmp) / "research.db")
    rq = engine.start("Does X explain Y?")
    source = engine.add_source(SourceRecord(title="Example prior work", doi="10.example/demo"))
    evidence = engine.add_evidence(
        source.id,
        locator="p. 3",
        excerpt="Example excerpt",
        summary="Prior work reports an association between X and Y.",
        relevance=0.9,
        support=0.7,
        verification=EvidenceVerification(
            existence=True,
            locator=True,
            entailment=True,
            scope_match=True,
            checked_by="human-demo",
        ),
    )
    engine.register_hypothesis(rq.id, "X contributes to Y", ["Y changes monotonically with X"])
    claim = engine.register_claim(
        "X is associated with Y in prior work",
        level=EvidenceLevel.E1,
        confidence=0.75,
        evidence_ids=[evidence.id],
    )
    print(rq.id, claim.id)
