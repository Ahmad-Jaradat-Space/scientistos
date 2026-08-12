from pathlib import Path

from scientistos.modules.manuscript_v05 import (
    CitationUse,
    FullManuscript,
    ManuscriptQuality,
    SectionArtifact,
)
from scientistos.modules.submission_v05 import ReferenceRecord, render_submission_bundle


def test_submission_bundle_inserts_sentence_level_citations_and_manifest(tmp_path: Path):
    q = ManuscriptQuality(1, 1, 1, 0, 0, 1, 1, ())
    sec = SectionArtifact(
        "Results",
        "The effect was 12.5%.",
        ("C1",),
        ("S1",),
        (),
        (CitationUse("S1", ("S1",), ("C1",)),),
        ("M1",),
    )
    m = FullManuscript("Title", "Bounded abstract.", (sec,), q, 1)
    ref = ReferenceRecord("S1", "Evidence paper", ("A. Author",), 2026, "Journal", "10.1/x")
    out = render_submission_bundle(m, {"S1": ref}, output_dir=tmp_path, authors=("Researcher",))
    tex = out.tex_path.read_text()
    bib = out.bib_path.read_text()
    manifest = out.manifest_path.read_text()
    assert "\\cite{" in tex and "Evidence paper" in bib and "M1" in manifest
