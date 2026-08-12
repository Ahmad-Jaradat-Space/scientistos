from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .experiment_portfolio import ExperimentCandidate, select_portfolio, should_stop_discovery


class DiscoveryPhase(StrEnum):
    OBSERVE = "observe"
    HYPOTHESIZE = "hypothesize"
    PRIOR_ART = "prior_art"
    DESIGN = "design"
    EXECUTE = "execute"
    ANALYZE = "analyze"
    FALSIFY = "falsify"
    UPDATE = "update"
    STOP = "stop"


@dataclass(frozen=True)
class DiscoveryState:
    cycle: int = 0
    phase: DiscoveryPhase = DiscoveryPhase.OBSERVE
    active_hypotheses: tuple[str, ...] = ()
    retained_negative_results: tuple[str, ...] = ()
    budget_remaining_fraction: float = 1.0
    repeated_null_rounds: int = 0
    best_information_gain: float = 1.0
    history: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiscoveryDecision:
    next_state: DiscoveryState
    selected_experiments: tuple[str, ...] = ()
    requires_human_authorization: bool = False
    reason: str = ""


def advance_discovery(
    state: DiscoveryState,
    *,
    candidates: list[ExperimentCandidate] | None = None,
    budget: float = 0.0,
    physical_or_external_execution: bool = False,
) -> DiscoveryDecision:
    """Deterministic control plane for closed-loop discovery.

    Reasoning content comes from Scientist/Auditor, but they do not own the transition. Negative
    results are retained and stopping is explicit, preventing endless novelty-seeking loops.
    """
    if state.phase == DiscoveryPhase.OBSERVE:
        phase = DiscoveryPhase.HYPOTHESIZE
        reason = "observations acquired; formulate competing hypotheses"
    elif state.phase == DiscoveryPhase.HYPOTHESIZE:
        phase = DiscoveryPhase.PRIOR_ART
        reason = "hypotheses must be checked against prior art before experimentation"
    elif state.phase == DiscoveryPhase.PRIOR_ART:
        phase = DiscoveryPhase.DESIGN
        reason = "prior-art coverage recorded; design discriminating experiments"
    elif state.phase == DiscoveryPhase.DESIGN:
        if not candidates:
            return DiscoveryDecision(state, reason="no experiment candidates available")
        portfolio = select_portfolio(candidates, budget)
        if not portfolio.selected:
            return DiscoveryDecision(state, reason="no candidate fits budget")
        next_state = DiscoveryState(
            **{
                **state.__dict__,
                "phase": DiscoveryPhase.EXECUTE,
                "history": state.history + ("portfolio_selected",),
            }
        )
        return DiscoveryDecision(
            next_state,
            tuple(x.id for x in portfolio.selected),
            physical_or_external_execution,
            "selected Pareto-efficient experiment portfolio",
        )
    elif state.phase == DiscoveryPhase.EXECUTE:
        phase = DiscoveryPhase.ANALYZE
        reason = "execution completed; analyze preregistered outcomes"
    elif state.phase == DiscoveryPhase.ANALYZE:
        phase = DiscoveryPhase.FALSIFY
        reason = "analysis complete; run adversarial and sensitivity tests"
    elif state.phase == DiscoveryPhase.FALSIFY:
        phase = DiscoveryPhase.UPDATE
        reason = "falsification complete; update hypothesis set and uncertainty"
    elif state.phase == DiscoveryPhase.UPDATE:
        stop = should_stop_discovery(
            best_information_gain=state.best_information_gain,
            repeated_null_rounds=state.repeated_null_rounds,
            budget_remaining_fraction=state.budget_remaining_fraction,
        )
        phase = DiscoveryPhase.STOP if stop else DiscoveryPhase.OBSERVE
        reason = "stopping rule met" if stop else "continue next evidence cycle"
    else:
        return DiscoveryDecision(state, reason="discovery already stopped")
    next_state = DiscoveryState(
        **{
            **state.__dict__,
            "phase": phase,
            "cycle": state.cycle + (1 if phase == DiscoveryPhase.OBSERVE else 0),
            "history": state.history + (reason,),
        }
    )
    return DiscoveryDecision(next_state, reason=reason)
