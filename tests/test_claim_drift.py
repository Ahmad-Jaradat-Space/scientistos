from scientistos.modules.claim_drift import audit_claim_drift


def test_claim_drift_blocks_causal_strengthening_numeric_and_hedge_removal():
    a = audit_claim_drift(
        "X may be associated with Y by 12 percent.",
        "X causes Y by 15 percent.",
    )
    assert not a.passed
    cats = {f.category for f in a.findings}
    assert {"numeric", "causal_strengthening", "uncertainty"} <= cats


def test_equivalent_claim_passes_simple_guard():
    assert audit_claim_drift("X is associated with Y.", "X is associated with Y.").passed
