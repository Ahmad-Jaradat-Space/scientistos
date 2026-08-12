from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class HypothesisBelief:
    hypothesis_id: str
    statement: str
    probability: float
    status: str = "active"  # active/falsified/supported

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("probability must be in [0,1]")


@dataclass(frozen=True)
class OutcomeModel:
    experiment_id: str
    outcomes: tuple[str, ...]
    likelihoods: Mapping[str, Mapping[str, float]]  # hypothesis -> outcome -> P(outcome|H)
    cost: float
    risk: float = 0.0
    feasibility: float = 1.0

    def __post_init__(self) -> None:
        if self.cost < 0 or not 0 <= self.risk <= 1 or not 0 <= self.feasibility <= 1:
            raise ValueError("invalid experiment metadata")
        for row in self.likelihoods.values():
            total = sum(float(row.get(o, 0.0)) for o in self.outcomes)
            if self.outcomes and not math.isclose(total, 1.0, abs_tol=1e-6):
                raise ValueError("outcome likelihoods must sum to one per hypothesis")


@dataclass(frozen=True)
class DiscoveryObservation:
    experiment_id: str
    outcome: str
    evidence_ids: tuple[str, ...]
    cycle: int
    negative_result: bool = False


@dataclass
class DiscoveryWorld:
    beliefs: dict[str, HypothesisBelief]
    observations: list[DiscoveryObservation] = field(default_factory=list)
    failed_experiments: dict[str, str] = field(default_factory=dict)
    budget_spent: float = 0.0
    cycle: int = 0

    @classmethod
    def from_hypotheses(cls, hypotheses: Sequence[tuple[str, str, float]]) -> DiscoveryWorld:
        rows = {i: HypothesisBelief(i, s, p) for i, s, p in hypotheses}
        _normalize_beliefs(rows)
        return cls(rows)

    @property
    def entropy(self) -> float:
        return _entropy([h.probability for h in self.beliefs.values() if h.status != "falsified"])

    def posterior_update(
        self,
        experiment: OutcomeModel,
        outcome: str,
        evidence_ids: Sequence[str] = (),
        *,
        negative_result: bool = False,
    ) -> None:
        if outcome not in experiment.outcomes:
            raise ValueError("unknown experiment outcome")
        weights = {}
        for hid, h in self.beliefs.items():
            likelihood = float(experiment.likelihoods.get(hid, {}).get(outcome, 0.0))
            weights[hid] = h.probability * likelihood
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("observed outcome had zero probability under all hypotheses")
        for hid, h in list(self.beliefs.items()):
            p = weights[hid] / total
            status = "falsified" if p < 0.01 else ("supported" if p > 0.95 else "active")
            self.beliefs[hid] = HypothesisBelief(hid, h.statement, p, status)
        self.cycle += 1
        self.budget_spent += experiment.cost
        self.observations.append(
            DiscoveryObservation(
                experiment.experiment_id, outcome, tuple(evidence_ids), self.cycle, negative_result
            )
        )

    def remember_failure(self, experiment_id: str, reason: str) -> None:
        self.failed_experiments[experiment_id] = reason

    def to_json(self) -> str:
        return json.dumps(
            {
                "beliefs": {k: h.__dict__ for k, h in self.beliefs.items()},
                "observations": [x.__dict__ for x in self.observations],
                "failed_experiments": self.failed_experiments,
                "budget_spent": self.budget_spent,
                "cycle": self.cycle,
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> DiscoveryWorld:
        p = json.loads(text)
        w = cls({k: HypothesisBelief(**v) for k, v in p["beliefs"].items()})
        w.observations = [DiscoveryObservation(**x) for x in p.get("observations", [])]
        w.failed_experiments = dict(p.get("failed_experiments", {}))
        w.budget_spent = float(p.get("budget_spent", 0))
        w.cycle = int(p.get("cycle", 0))
        return w


@dataclass(frozen=True)
class ExperimentValue:
    experiment_id: str
    expected_information_gain: float
    scientific_value: float
    expected_entropy_after: float
    cost: float
    risk: float


def expected_information_gain(world: DiscoveryWorld, experiment: OutcomeModel) -> ExperimentValue:
    active = [h for h in world.beliefs.values() if h.status != "falsified"]
    prior = {h.hypothesis_id: h.probability for h in active}
    z = sum(prior.values())
    prior = {k: v / z for k, v in prior.items()}
    prior_entropy = _entropy(prior.values())
    expected_post_entropy = 0.0
    for outcome in experiment.outcomes:
        po = sum(
            prior[h] * float(experiment.likelihoods.get(h, {}).get(outcome, 0.0)) for h in prior
        )
        if po <= 0:
            continue
        post = [
            prior[h] * float(experiment.likelihoods.get(h, {}).get(outcome, 0.0)) / po
            for h in prior
        ]
        expected_post_entropy += po * _entropy(post)
    eig = max(0.0, prior_entropy - expected_post_entropy)
    value = eig * experiment.feasibility / (1 + experiment.cost + 2 * experiment.risk)
    return ExperimentValue(
        experiment.experiment_id,
        eig,
        value,
        expected_post_entropy,
        experiment.cost,
        experiment.risk,
    )


def rank_experiments(
    world: DiscoveryWorld, experiments: Sequence[OutcomeModel], *, exclude_failed: bool = True
) -> tuple[ExperimentValue, ...]:
    rows = []
    for e in experiments:
        if exclude_failed and e.experiment_id in world.failed_experiments:
            continue
        rows.append(expected_information_gain(world, e))
    return tuple(
        sorted(rows, key=lambda x: (x.scientific_value, x.expected_information_gain), reverse=True)
    )


@dataclass(frozen=True)
class StopDecision:
    stop: bool
    reason: str
    max_posterior: float
    entropy: float


def discovery_stop(
    world: DiscoveryWorld,
    *,
    budget: float,
    max_cycles: int = 50,
    confidence_threshold: float = 0.97,
    entropy_threshold: float = 0.08,
) -> StopDecision:
    maxp = max((h.probability for h in world.beliefs.values()), default=0.0)
    ent = world.entropy
    if world.budget_spent >= budget:
        return StopDecision(True, "budget_exhausted", maxp, ent)
    if world.cycle >= max_cycles:
        return StopDecision(True, "cycle_limit", maxp, ent)
    if maxp >= confidence_threshold and ent <= entropy_threshold:
        return StopDecision(True, "posterior_concentrated", maxp, ent)
    if not any(h.status == "active" for h in world.beliefs.values()):
        return StopDecision(True, "no_active_hypotheses", maxp, ent)
    return StopDecision(False, "continue", maxp, ent)


def save_world(world: DiscoveryWorld, path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = world.to_json()
    p.write_text(text, encoding="utf-8")
    return text


def load_world(path: str | Path) -> DiscoveryWorld:
    return DiscoveryWorld.from_json(Path(path).read_text(encoding="utf-8"))


def _entropy(values) -> float:
    return -sum(float(p) * math.log(max(float(p), 1e-15), 2) for p in values if p > 0)


def _normalize_beliefs(rows: dict[str, HypothesisBelief]) -> None:
    total = sum(x.probability for x in rows.values())
    if total <= 0:
        raise ValueError("hypothesis prior mass must be positive")
    for k, h in list(rows.items()):
        rows[k] = HypothesisBelief(h.hypothesis_id, h.statement, h.probability / total, h.status)
