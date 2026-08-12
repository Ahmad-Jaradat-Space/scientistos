from scientistos.modules.manuscript_integrity_v06 import *
from scientistos.modules.manuscript_v05 import FullManuscript, ManuscriptQuality, SectionArtifact
from scientistos.modules.review_calibration_v06 import *
from scientistos.modules.review_v05 import AggregatedIssue


def test_review_calibration_and_dedup():
    c = calibrate_predictions(
        "r", {("c", "stats")}, {("c", "stats")}, {("c", "stats"), ("d", "evidence")}
    )
    assert c.precision == 1
    a = AggregatedIssue("c", "statistics", "model fails assumption", 4, 0.7, 1, (), (), 2.8)
    b = AggregatedIssue(
        "c", "statistics", "the model fails the assumption badly", 5, 0.5, 1, (), (), 2.5
    )
    d = semantic_deduplicate_issues([a, b], threshold=0.4)
    assert len(d) == 1 and d[0].severity == 5


def test_manuscript_global_numeric_audit():
    q = ManuscriptQuality(1, 1, 1, 0, 0, 1, 1, ())
    s = SectionArtifact("Results", "The estimate was 2.0.", ("c1",), (), (), ())
    m = FullManuscript("T", "Abstract.", (s,), q, 0, ())
    a = ManuscriptIntegrityAuditor().audit(m, claims={"c1": "The estimate was 2.0."})
    assert a.valid
    b = ManuscriptIntegrityAuditor().audit(
        FullManuscript("T", "Value 9.9.", (s,), q, 0, ()), claims={"c1": "The estimate was 2.0."}
    )
    assert not b.valid
