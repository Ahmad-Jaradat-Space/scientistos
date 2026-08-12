from scientistos.modules.review import (
    ReviewDimension,
    ReviewFinding,
    ReviewReport,
    dimensions_for_project,
)


def test_dynamic_review_dimensions_and_blocking_findings():
    dims = dimensions_for_project(has_empirical_results=True, has_code=True, target_journal=True)
    assert ReviewDimension.STATISTICS in dims
    assert ReviewDimension.REPRODUCIBILITY in dims
    finding = ReviewFinding(
        ReviewDimension.METHODOLOGY, 5, "Methods", "fatal", "evidence", "fix", 0.9
    )
    assert ReviewReport((finding,), "x", "family").blocking == (finding,)
