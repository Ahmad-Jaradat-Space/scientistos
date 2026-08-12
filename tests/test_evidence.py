from scientistos.modules.evidence import (
    ConservativeLexicalVerifier,
    EvidencePassage,
    SupportLabel,
    lexical_overlap,
    numeric_tokens,
    verify_bundle,
)


def test_lexical_verifier_never_claims_semantic_entailment():
    passage = EvidencePassage("s1", "page 2", "The experiment improved accuracy by 12 percent.")
    decision = ConservativeLexicalVerifier().verify("Accuracy improved by 12 percent", passage)
    assert decision.label == SupportLabel.INSUFFICIENT
    assert decision.entailment < 0.5
    assert not decision.hard_pass


def test_numeric_disagreement_is_detected():
    passage = EvidencePassage("s1", "p.1", "The measured value was 10.5 units.")
    decision = ConservativeLexicalVerifier().verify("The measured value was 11.5 units", passage)
    assert decision.numerical_agreement is False


def test_bundle_confidence_is_bounded():
    ps = [
        EvidencePassage("s1", "p1", "alpha beta gamma"),
        EvidencePassage("s2", "p2", "alpha beta delta"),
    ]
    bundle = verify_bundle("alpha beta", ps, ConservativeLexicalVerifier())
    assert 0 <= bundle.confidence_ceiling < 0.5
    assert lexical_overlap("a b", "a c") > 0
    assert numeric_tokens("x=2.5 and 8%") == ("2.5", "8")
