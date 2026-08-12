import asyncio
import json

import pytest

from scientistos.modules.evidence import (
    EvidencePassage,
    IndependentVerificationPanel,
    StructuredModelClaimVerifier,
    SupportLabel,
)
from scientistos.providers.mock import MockProvider
from scientistos.providers.router import ModelRoute, TaskClass


def route(name, family):
    return ModelRoute(name, family, frozenset({TaskClass.AUDIT}))


def response(label="supports", entailment=0.9):
    return json.dumps(
        {
            "label": label,
            "relevance": 0.95,
            "entailment": entailment,
            "scope_match": 0.9,
            "numerical_agreement": True,
            "rationale": "directly stated",
        }
    )


def test_cross_family_panel_fail_closed():
    a = StructuredModelClaimVerifier(MockProvider(response()), route("a", "fam-a"))
    b = StructuredModelClaimVerifier(MockProvider(response()), route("b", "fam-b"))
    panel = IndependentVerificationPanel([a, b])
    result = asyncio.run(panel.verify("x", EvidencePassage("s", "p1", "x")))
    assert result.final.label == SupportLabel.SUPPORTS
    assert result.final.hard_pass


def test_disagreement_becomes_mixed_or_insufficient():
    a = StructuredModelClaimVerifier(MockProvider(response("supports")), route("a", "fam-a"))
    b = StructuredModelClaimVerifier(MockProvider(response("contradicts")), route("b", "fam-b"))
    result = asyncio.run(
        IndependentVerificationPanel([a, b]).verify("x", EvidencePassage("s", "p1", "x"))
    )
    assert result.final.label == SupportLabel.MIXED
    assert result.divergence


def test_same_family_panel_rejected():
    a = StructuredModelClaimVerifier(MockProvider(response()), route("a", "same"))
    b = StructuredModelClaimVerifier(MockProvider(response()), route("b", "same"))
    with pytest.raises(ValueError):
        IndependentVerificationPanel([a, b])


def test_bad_json_contract_rejected():
    verifier = StructuredModelClaimVerifier(
        MockProvider('{"label":"supports"}'), route("a", "fam-a")
    )
    with pytest.raises(ValueError):
        asyncio.run(verifier.verify("x", EvidencePassage("s", "p1", "x")))
