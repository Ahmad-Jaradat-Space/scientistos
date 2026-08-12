from scientistos.modules.autonomous_discovery import (
    DiscoveryPhase,
    DiscoveryState,
    advance_discovery,
)
from scientistos.modules.experiment_portfolio import ExperimentCandidate


def test_closed_loop_control_plane_and_human_gate():
    s = DiscoveryState()
    for expected in [DiscoveryPhase.HYPOTHESIZE, DiscoveryPhase.PRIOR_ART, DiscoveryPhase.DESIGN]:
        d = advance_discovery(s)
        s = d.next_state
        assert s.phase == expected
    d = advance_discovery(
        s,
        candidates=[ExperimentCandidate("e1", 1, 1, 1, 1)],
        budget=1,
        physical_or_external_execution=True,
    )
    assert d.next_state.phase == DiscoveryPhase.EXECUTE and d.requires_human_authorization
