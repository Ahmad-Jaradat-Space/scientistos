import asyncio
import json

from scientistos.modules.manuscript_v04 import JournalProfile
from scientistos.modules.manuscript_v05 import (
    CitationUse,
    EvidenceLockedPaperComposer,
    SectionArtifact,
    score_manuscript,
)


class Provider:
    async def complete(self, *, system, user, temperature=0.0):
        if "outline" in system.lower():
            return json.dumps(
                {
                    "sections": [
                        {
                            "title": "Introduction",
                            "purpose": "gap",
                            "claim_ids": ["C1"],
                            "source_focus": "prior",
                        },
                        {
                            "title": "Results",
                            "purpose": "result",
                            "claim_ids": ["C1"],
                            "source_focus": "",
                        },
                    ]
                }
            )
        if "bounded scientific abstract" in system:
            return json.dumps({"abstract": "We report a verified result."})
        if "Revise this section" in system:
            p = json.loads(user)["section"]
            return json.dumps({k: v for k, v in p.items() if k != "title"})
        title = json.loads(user)["title"]
        text = (
            "The result shows a verified effect."
            if title == "Results"
            else "Evidence motivates the study."
        )
        return json.dumps(
            {
                "text": text,
                "used_claim_ids": ["C1"] if title in {"Introduction", "Results"} else [],
                "used_source_ids": ["S1"],
                "used_figure_ids": [],
                "citation_map": [
                    {
                        "sentence_id": "S1",
                        "source_ids": ["S1"],
                        "claim_ids": ["C1"] if title in {"Introduction", "Results"} else [],
                    }
                ],
            }
        )


def test_full_composer_enforces_required_sections_and_state_ids():
    journal = JournalProfile(
        "J", required_sections=("Introduction", "Methods", "Results", "Discussion")
    )
    paper = asyncio.run(
        EvidenceLockedPaperComposer(Provider()).compose(
            title="T",
            journal=journal,
            claim_packet={"C1": "Effect exists"},
            source_packet={"S1": "Source"},
            max_revision_rounds=1,
            target_quality=0.1,
        )
    )
    titles = {s.title for s in paper.sections}
    assert {"Introduction", "Methods", "Results", "Discussion"} <= titles
    assert paper.abstract


def test_quality_score_penalizes_missing_evidence():
    good = SectionArtifact(
        "Results",
        "The result shows an effect.",
        ("C1",),
        ("S1",),
        (),
        (CitationUse("S1", ("S1",), ("C1",)),),
    )
    bad = SectionArtifact(
        "Results", "[MISSING EVIDENCE] The result shows an effect.", (), (), (), ()
    )
    j = JournalProfile("J", required_sections=("Results",))
    assert score_manuscript([good], j, {"C1"}).score > score_manuscript([bad], j, {"C1"}).score


def test_numeric_grounding_penalizes_invented_result_number():
    from scientistos.modules.manuscript_v04 import JournalProfile
    from scientistos.modules.manuscript_v05 import CitationUse, SectionArtifact, score_manuscript

    journal = JournalProfile(name="J", required_sections=("Results",))
    section = SectionArtifact(
        "Results",
        "The observed effect was 12.5%.",
        ("C1",),
        ("S1",),
        (),
        (CitationUse("S1", ("S1",), ("C1",)),),
    )
    q = score_manuscript(
        (section,), journal, {"C1"}, evidence_texts=("The observed effect was 10.0%.",)
    )
    assert q.numeric_consistency < 1.0
    assert any("12.5" in x for x in q.issues)


def test_numeric_grounding_accepts_number_present_in_frozen_evidence():
    from scientistos.modules.manuscript_v04 import JournalProfile
    from scientistos.modules.manuscript_v05 import CitationUse, SectionArtifact, score_manuscript

    journal = JournalProfile(name="J", required_sections=("Results",))
    section = SectionArtifact(
        "Results",
        "The observed effect was 12.5%.",
        ("C1",),
        ("S1",),
        (),
        (CitationUse("S1", ("S1",), ("C1",)),),
    )
    q = score_manuscript(
        (section,), journal, {"C1"}, evidence_texts=("The observed effect was 12.5%.",)
    )
    assert q.numeric_consistency == 1.0
