from scientistos.models import FigureSpec
from scientistos.modules.visualization import audit_figure_spec


def test_figure_requires_scientific_lineage():
    fig = FigureSpec(purpose="pretty", claim_ids=[], data_result_ids=[], figure_type="scatter")
    audit = audit_figure_spec(fig)
    assert not audit.passed
    assert len(audit.issues) >= 2
