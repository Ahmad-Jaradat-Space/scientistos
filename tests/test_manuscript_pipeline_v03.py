from scientistos.modules.manuscript_pipeline import assemble_manuscript, default_imrad_plan


def test_full_manuscript_plan_is_complete_and_fail_visible():
    p = default_imrad_plan("Test", ("c1",), target_venue="Journal X")
    assert len(p.sections) == 7
    pkg = assemble_manuscript(p, {"Introduction": "Verified intro"}, {"c1"}, set())
    assert "[MISSING SECTION CONTENT]" in pkg.markdown
    assert pkg.missing_claims == ()
