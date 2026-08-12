from scientistos.modules.review import ReviewDimension, ReviewFinding, ReviewReport
from scientistos.modules.review_workflow import ReviewRound, finding_key, synthesize_review_round


def f(sev=4):
    return ReviewFinding(
        ReviewDimension.METHODOLOGY,
        sev,
        "C1",
        "confounding",
        "packet evidence",
        "run sensitivity",
        0.9,
    )


def test_review_synthesis_and_traceability():
    r = ReviewReport((f(),), "m", "fam", "major")
    syn = synthesize_review_round((r,))
    assert syn.blocking and "revision" in syn.decision
    prev = ReviewRound(1, (r,), {}, (finding_key(f()),))
    syn2 = synthesize_review_round((r,), prev)
    assert syn2.traceability[0][1] == "regressed"
