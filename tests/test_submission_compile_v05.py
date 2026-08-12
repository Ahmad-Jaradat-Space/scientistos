import json

from scientistos.modules.submission_v05 import SubmissionBundle, validate_submission_bundle


def test_validate_submission_bundle_hashes_and_citations(tmp_path):
    tex = "\\documentclass{article}\n\\begin{document}\nText \\cite{A2026}.\n\\end{document}\n"
    bib = "@article{A2026,\n title={T}\n}\n"
    tp = tmp_path / "main.tex"
    bp = tmp_path / "references.bib"
    mp = tmp_path / "submission-manifest.json"
    tp.write_text(tex)
    bp.write_text(bib)
    import hashlib

    mp.write_text(
        json.dumps(
            {
                "tex_sha256": hashlib.sha256(tex.encode()).hexdigest(),
                "bib_sha256": hashlib.sha256(bib.encode()).hexdigest(),
            }
        )
    )
    bundle = SubmissionBundle(tmp_path, tp, bp, mp, "x")
    assert validate_submission_bundle(bundle) == ()
    tp.write_text(tex.replace("A2026", "Missing"))
    issues = validate_submission_bundle(bundle)
    assert any("TeX hash" in x for x in issues)
    assert any("missing from bibliography" in x for x in issues)
