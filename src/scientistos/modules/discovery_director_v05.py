from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..providers.base import ModelProvider
from .discovery_agent import DiscoveryAgent, ProposedExperiment, ProposedHypothesis
from .discovery_v05 import (
    DiscoveryWorld,
    OutcomeModel,
    discovery_stop,
    rank_experiments,
    save_world,
)


@dataclass(frozen=True)
class ExecutedOutcome:
    experiment_id: str
    outcome: str
    evidence_ids: tuple[str, ...]
    negative_result: bool
    notes: str = ""


class ExperimentExecutionHook(Protocol):
    async def execute(self, experiment: ProposedExperiment) -> ExecutedOutcome: ...


@dataclass(frozen=True)
class DiscoveryCycleRecord:
    cycle: int
    selected_experiments: tuple[str, ...]
    outcomes: tuple[ExecutedOutcome, ...]
    entropy_before: float
    entropy_after: float
    max_posterior: float
    stop_reason: str


@dataclass(frozen=True)
class AutonomousDiscoveryResult:
    world: DiscoveryWorld
    hypotheses: tuple[ProposedHypothesis, ...]
    cycles: tuple[DiscoveryCycleRecord, ...]
    stopped_reason: str


class AutonomousDiscoveryDirector:
    """Long-horizon autonomous discovery director with Bayesian world state and hard execution gates.

    Generation is delegated to models, but selection/stopping/state updates are deterministic. Each
    experiment must expose a discrete outcome model before execution, which makes expected information
    gain and posterior updates auditable. External/physical execution is refused without an explicit
    authorization flag supplied by the host application.
    """

    def __init__(
        self,
        provider: ModelProvider,
        executor: ExperimentExecutionHook,
        *,
        prior_art_check: Callable[[Sequence[ProposedHypothesis]], Awaitable[Mapping[str, str]]]
        | None = None,
        max_parallel: int = 2,
    ) -> None:
        self.provider = provider
        self.agent = DiscoveryAgent(provider)
        self.executor = executor
        self.prior_art_check = prior_art_check
        self.max_parallel = max(1, max_parallel)

    async def run(
        self,
        *,
        observation_packet: str,
        budget: float,
        max_cycles: int = 12,
        hypotheses_n: int = 5,
        experiments_n: int = 6,
        checkpoint: str | Path | None = None,
        external_or_physical_execution: bool = False,
        human_authorized: bool = False,
    ) -> AutonomousDiscoveryResult:
        if external_or_physical_execution and not human_authorized:
            raise PermissionError(
                "external/physical autonomous execution requires explicit human authorization"
            )
        hypotheses = await self.agent.propose_hypotheses(observation_packet, n=hypotheses_n)
        if self.prior_art_check:
            prior = await self.prior_art_check(hypotheses)
            # The prior-art checker may falsify novelty, not empirical truth. Preserve it in the model prompt.
            observation_packet += "\nPRIOR-ART CHECK:\n" + json.dumps(dict(prior), sort_keys=True)
        world = DiscoveryWorld.from_hypotheses(
            [(f"H{i + 1}", h.statement, 1 / len(hypotheses)) for i, h in enumerate(hypotheses)]
        )
        records = []
        stopped = "cycle_limit"
        for _ in range(max_cycles):
            stop = discovery_stop(world, budget=budget, max_cycles=max_cycles)
            if stop.stop:
                stopped = stop.reason
                break
            experiments = await self.agent.propose_experiments(hypotheses, n=experiments_n)
            outcome_models = await self._outcome_models(hypotheses, experiments)
            remaining = max(0.0, budget - world.budget_spent)
            ranked = [r for r in rank_experiments(world, outcome_models) if r.cost <= remaining]
            if not ranked:
                stopped = "no_affordable_informative_experiment"
                break
            chosen_ids = [r.experiment_id for r in ranked[: self.max_parallel]]
            by_title = {_experiment_id(e): e for e in experiments}
            by_model = {m.experiment_id: m for m in outcome_models}
            chosen = [by_title[x] for x in chosen_ids if x in by_title]
            before = world.entropy
            sem = asyncio.Semaphore(self.max_parallel)

            async def run_one(e: ProposedExperiment):
                async with sem:
                    return await self.executor.execute(e)

            rows = await asyncio.gather(*(run_one(e) for e in chosen), return_exceptions=True)
            outcomes = []
            for e, row in zip(chosen, rows, strict=True):
                eid = _experiment_id(e)
                if isinstance(row, Exception):
                    world.remember_failure(eid, f"{type(row).__name__}: {row}")
                    continue
                if row.experiment_id != eid:
                    raise ValueError("executor returned outcome for wrong experiment")
                model = by_model[eid]
                if row.outcome not in model.outcomes:
                    raise ValueError("executor outcome not declared in pre-execution outcome model")
                world.posterior_update(
                    model, row.outcome, row.evidence_ids, negative_result=row.negative_result
                )
                outcomes.append(row)
            if not outcomes:
                stopped = "all_selected_experiments_failed"
                break
            after = world.entropy
            maxp = max(h.probability for h in world.beliefs.values())
            stop = discovery_stop(world, budget=budget, max_cycles=max_cycles)
            records.append(
                DiscoveryCycleRecord(
                    world.cycle,
                    tuple(chosen_ids),
                    tuple(outcomes),
                    before,
                    after,
                    maxp,
                    stop.reason,
                )
            )
            if checkpoint:
                save_world(world, checkpoint)
            if stop.stop:
                stopped = stop.reason
                break
        return AutonomousDiscoveryResult(world, hypotheses, tuple(records), stopped)

    async def _outcome_models(
        self, hypotheses: Sequence[ProposedHypothesis], experiments: Sequence[ProposedExperiment]
    ) -> tuple[OutcomeModel, ...]:
        raw = await self.provider.complete(
            system=(
                "Before any experiment runs, define an auditable discrete outcome model. Return STRICT JSON "
                "{experiments:[{experiment_id:str,outcomes:[str],cost:number,risk:0..1,feasibility:0..1,"
                "likelihoods:{hypothesis_id:{outcome:probability}}}]}. Probabilities must sum to one for each hypothesis. "
                "Use broad outcome categories that the declared primary outcome can actually distinguish. Do not invent observed results."
            ),
            user=json.dumps(
                {
                    "hypotheses": {f"H{i + 1}": h.__dict__ for i, h in enumerate(hypotheses)},
                    "experiments": {_experiment_id(e): e.__dict__ for e in experiments},
                },
                sort_keys=True,
            ),
            temperature=0.0,
        )
        p = _json(raw)
        rows = p.get("experiments", [])
        allowed = {_experiment_id(e) for e in experiments}
        out = []
        if not isinstance(rows, list):
            raise ValueError("outcome model experiments must be a list")
        for row in rows:
            if not isinstance(row, dict):
                continue
            eid = str(row.get("experiment_id", ""))
            if eid not in allowed:
                raise ValueError("outcome model invented experiment ID")
            outcomes = tuple(str(x) for x in row.get("outcomes", []))
            likelihoods = {
                str(h): {str(o): float(v) for o, v in vals.items()}
                for h, vals in dict(row.get("likelihoods", {})).items()
            }
            expected_h = {f"H{i + 1}" for i in range(len(hypotheses))}
            if set(likelihoods) != expected_h:
                raise ValueError("outcome model must cover every hypothesis")
            out.append(
                OutcomeModel(
                    eid,
                    outcomes,
                    likelihoods,
                    float(row.get("cost", 1.0)),
                    float(row.get("risk", 0.0)),
                    float(row.get("feasibility", 1.0)),
                )
            )
        if set(m.experiment_id for m in out) != allowed:
            raise ValueError("outcome model must cover every proposed experiment")
        return tuple(out)


def _experiment_id(e: ProposedExperiment) -> str:
    import hashlib

    return "E" + hashlib.sha256((e.title + "\n" + e.design).encode()).hexdigest()[:12]


def _json(raw: str) -> dict[str, object]:
    v = raw.strip()
    if v.startswith("```"):
        v = "\n".join(v.splitlines()[1:-1]).strip()
    p = json.loads(v)
    if not isinstance(p, dict):
        raise ValueError("expected JSON object")
    return p
