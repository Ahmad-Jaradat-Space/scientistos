import asyncio
import json

from scientistos.modules.peer_review import (
    IndependentReviewPanel,
    ReviewerConfig,
    StructuredReviewer,
)
from scientistos.modules.review import ReviewDimension
from scientistos.providers.mock import MockProvider
from scientistos.providers.router import ModelRoute, TaskClass


def payload(severity):
    return json.dumps(
        {
            "decision": "major",
            "findings": [
                {
                    "dimension": "methodology",
                    "severity": severity,
                    "claim_or_location": "Methods",
                    "problem": "issue",
                    "evidence": "packet",
                    "required_action": "fix",
                    "confidence": 0.9,
                }
            ],
        }
    )


def reviewer(name, family, severity):
    route = ModelRoute(name, family, frozenset({TaskClass.AUDIT}))
    return StructuredReviewer(
        MockProvider(payload(severity)), ReviewerConfig(route, (ReviewDimension.METHODOLOGY,))
    )


def test_cross_family_review_panel_surfaces_blockers():
    panel = IndependentReviewPanel([reviewer("a", "fa", 5), reviewer("b", "fb", 2)])
    result = asyncio.run(panel.review("paper packet"))
    assert result.family_count == 2
    assert len(result.blocking_findings) == 1
