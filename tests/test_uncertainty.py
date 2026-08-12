from scientistos.models import EvidenceLevel
from scientistos.modules.uncertainty import UncertaintyEnvelope, propagate


def test_uncertainty_cannot_get_stronger_in_synthesis():
    x = UncertaintyEnvelope(EvidenceLevel.E4, 0.9, lower_bound=1.0, upper_bound=2.0)
    y = UncertaintyEnvelope(
        EvidenceLevel.E2, 0.6, lower_bound=0.5, upper_bound=2.5, caveats=("small n",)
    )
    out = propagate([x, y])
    assert out.evidence_level == EvidenceLevel.E2
    assert out.confidence == 0.6
    assert "small n" in out.caveats
