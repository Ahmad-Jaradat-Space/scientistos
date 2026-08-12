from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, Protocol, TypeVar

from .experiment_search import ObjectiveScore

T = TypeVar("T")


class MultiFidelityEvaluator(Protocol[T]):
    async def evaluate(self, candidate: T, fidelity: int) -> ObjectiveScore: ...


@dataclass(frozen=True)
class SearchBudget:
    max_cost: float
    max_evaluations: int
    max_depth: int = 8
    fidelities: tuple[int, ...] = (1, 3, 9)
    patience: int = 8

    def __post_init__(self) -> None:
        if self.max_cost <= 0 or self.max_evaluations < 1 or self.max_depth < 1:
            raise ValueError("invalid search budget")
        if not self.fidelities or any(x <= 0 for x in self.fidelities):
            raise ValueError("positive fidelities required")
        if tuple(sorted(set(self.fidelities))) != self.fidelities:
            raise ValueError("fidelities must be strictly increasing")


@dataclass
class CandidateRecord(Generic[T]):
    candidate: T
    fingerprint: str
    parent: str | None
    depth: int
    fidelity: int
    score: ObjectiveScore
    status: str = "evaluated"
    visits: int = 1
    failures: int = 0
    children: set[str] = field(default_factory=set)

    @property
    def utility(self) -> float:
        return self.score.primary * self.score.validity


@dataclass(frozen=True)
class SearchTrace(Generic[T]):
    best: T
    best_score: ObjectiveScore
    records: tuple[CandidateRecord[T], ...]
    spent: float
    evaluations: int
    stopped_reason: str
    unique_candidates: int


def canonical_fingerprint(candidate: object) -> str:
    try:
        payload = json.dumps(
            candidate, sort_keys=True, default=lambda x: getattr(x, "__dict__", repr(x))
        )
    except TypeError:
        payload = repr(candidate)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AdaptiveExperimentSearcher(Generic[T]):
    """Parallel, multi-fidelity, failure-aware search for executable scientific tasks.

    The scheduler combines best-first search, UCB exploration, duplicate suppression, successive
    promotion to higher fidelity, and patience-based stopping. Scores remain *task objectives*;
    scientific validity is still governed by provenance/falsification layers outside this class.
    """

    def __init__(
        self,
        *,
        mutator: Callable[[T, int], Awaitable[list[T]]],
        evaluator: MultiFidelityEvaluator[T] | Callable[[T, int], Awaitable[ObjectiveScore]],
        workers: int = 4,
        branching: int = 4,
        exploration: float = 0.7,
        cost_weight: float = 0.02,
        validity_floor: float = 0.6,
        promotion_fraction: float = 0.35,
    ) -> None:
        if workers < 1 or branching < 1 or not 0 < promotion_fraction <= 1:
            raise ValueError("invalid searcher configuration")
        self.mutator = mutator
        self.evaluator = evaluator
        self.workers = workers
        self.branching = branching
        self.exploration = exploration
        self.cost_weight = cost_weight
        self.validity_floor = validity_floor
        self.promotion_fraction = promotion_fraction

    async def _evaluate(self, candidate: T, fidelity: int) -> ObjectiveScore:
        if hasattr(self.evaluator, "evaluate"):
            return await self.evaluator.evaluate(candidate, fidelity)  # type: ignore[union-attr]
        return await self.evaluator(candidate, fidelity)  # type: ignore[operator]

    async def search(self, root: T, budget: SearchBudget) -> SearchTrace[T]:
        sem = asyncio.Semaphore(self.workers)
        records: dict[str, CandidateRecord[T]] = {}
        spent = 0.0
        evaluations = 0
        best_fp: str | None = None
        best_utility = -math.inf
        no_improve = 0

        async def ev(candidate: T, fidelity: int):
            async with sem:
                try:
                    score = await self._evaluate(candidate, fidelity)
                    return score, None
                except Exception as exc:  # search must survive bad generated programs
                    return None, exc

        root_fp = canonical_fingerprint(root)
        root_score, error = await ev(root, budget.fidelities[0])
        if error is not None or root_score is None:
            raise RuntimeError(f"root evaluation failed: {error}")
        if root_score.cost > budget.max_cost:
            raise ValueError("root evaluation exceeds cost budget")
        records[root_fp] = CandidateRecord(root, root_fp, None, 0, budget.fidelities[0], root_score)
        spent += root_score.cost
        evaluations += 1
        best_fp = root_fp
        best_utility = root_score.utility(cost_weight=self.cost_weight)

        def acquisition(rec: CandidateRecord[T]) -> float:
            total = max(2, sum(r.visits for r in records.values()))
            exploit = rec.score.utility(cost_weight=self.cost_weight)
            explore = self.exploration * math.sqrt(math.log(total) / max(1, rec.visits))
            fidelity_bonus = 0.05 * (rec.fidelity / budget.fidelities[-1])
            failure_penalty = 0.2 * rec.failures
            return exploit + explore + fidelity_bonus - failure_penalty

        stop_reason = "evaluation_budget"
        while evaluations < budget.max_evaluations and spent < budget.max_cost:
            if no_improve >= budget.patience:
                stop_reason = "patience"
                break
            expandable = [
                r for r in records.values() if r.depth < budget.max_depth and r.status != "invalid"
            ]
            if not expandable:
                stop_reason = "no_expandable_candidates"
                break
            parent = max(expandable, key=acquisition)
            parent.visits += 1
            children = await self.mutator(parent.candidate, self.branching)
            fresh: list[tuple[T, str]] = []
            for child in children:
                fp = canonical_fingerprint(child)
                if fp not in records and all(fp != x[1] for x in fresh):
                    fresh.append((child, fp))
            if not fresh:
                parent.failures += 1
                no_improve += 1
                continue

            remaining_evals = budget.max_evaluations - evaluations
            fresh = fresh[:remaining_evals]
            rows = await asyncio.gather(*(ev(c, budget.fidelities[0]) for c, _ in fresh))
            eligible_for_promotion: list[CandidateRecord[T]] = []
            improved = False
            for (candidate, fp), (score, err) in zip(fresh, rows, strict=True):
                evaluations += 1
                if err is not None or score is None:
                    parent.failures += 1
                    continue
                if spent + score.cost > budget.max_cost:
                    stop_reason = "cost_budget"
                    break
                spent += score.cost
                status = "evaluated" if score.validity >= self.validity_floor else "invalid"
                rec = CandidateRecord(
                    candidate,
                    fp,
                    parent.fingerprint,
                    parent.depth + 1,
                    budget.fidelities[0],
                    score,
                    status=status,
                )
                records[fp] = rec
                parent.children.add(fp)
                if status != "invalid":
                    eligible_for_promotion.append(rec)
                    u = score.utility(cost_weight=self.cost_weight)
                    if u > best_utility:
                        best_utility, best_fp, improved = u, fp, True
            if stop_reason == "cost_budget":
                break

            # Successive promotion: only top low-fidelity candidates consume higher-fidelity budget.
            eligible_for_promotion.sort(
                key=lambda r: r.score.utility(cost_weight=self.cost_weight), reverse=True
            )
            promote_n = (
                max(1, int(math.ceil(len(eligible_for_promotion) * self.promotion_fraction)))
                if eligible_for_promotion
                else 0
            )
            promoted = eligible_for_promotion[:promote_n]
            for fidelity in budget.fidelities[1:]:
                if (
                    not promoted
                    or evaluations >= budget.max_evaluations
                    or spent >= budget.max_cost
                ):
                    break
                promoted = promoted[: budget.max_evaluations - evaluations]
                p_rows = await asyncio.gather(*(ev(r.candidate, fidelity) for r in promoted))
                next_round: list[CandidateRecord[T]] = []
                for rec, (score, err) in zip(promoted, p_rows, strict=True):
                    evaluations += 1
                    if err is not None or score is None:
                        rec.failures += 1
                        continue
                    if spent + score.cost > budget.max_cost:
                        stop_reason = "cost_budget"
                        break
                    spent += score.cost
                    rec.fidelity = fidelity
                    rec.score = score
                    rec.status = "evaluated" if score.validity >= self.validity_floor else "invalid"
                    if rec.status != "invalid":
                        next_round.append(rec)
                        u = score.utility(cost_weight=self.cost_weight)
                        if u > best_utility:
                            best_utility, best_fp, improved = u, rec.fingerprint, True
                if stop_reason == "cost_budget":
                    break
                next_round.sort(
                    key=lambda r: r.score.utility(cost_weight=self.cost_weight), reverse=True
                )
                keep = (
                    max(1, int(math.ceil(len(next_round) * self.promotion_fraction)))
                    if next_round
                    else 0
                )
                promoted = next_round[:keep]
            no_improve = 0 if improved else no_improve + 1
            if stop_reason == "cost_budget":
                break

        assert best_fp is not None
        best = records[best_fp]
        if evaluations >= budget.max_evaluations and stop_reason == "evaluation_budget":
            stop_reason = "evaluation_budget"
        elif spent >= budget.max_cost and stop_reason == "evaluation_budget":
            stop_reason = "cost_budget"
        return SearchTrace(
            best.candidate,
            best.score,
            tuple(records.values()),
            spent,
            evaluations,
            stop_reason,
            len(records),
        )


def _trace_candidate(candidate: object) -> object:
    """Return a JSON-safe, content-preserving candidate representation.

    Search provenance must retain the proposed program/configuration, not merely its hash.
    The serializer is deliberately conservative: public dataclass/dict/list/scalar content is
    retained, bytes are represented by digest+length, and opaque objects fall back to repr.
    Callers should therefore never place credentials inside experiment candidates.
    """
    from dataclasses import asdict, is_dataclass

    if candidate is None or isinstance(candidate, (str, int, float, bool)):
        return candidate
    if isinstance(candidate, bytes):
        return {
            "type": "bytes",
            "sha256": hashlib.sha256(candidate).hexdigest(),
            "length": len(candidate),
        }
    if is_dataclass(candidate):
        return _trace_candidate(asdict(candidate))
    if isinstance(candidate, dict):
        return {
            str(k): _trace_candidate(v)
            for k, v in sorted(candidate.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(candidate, (list, tuple)):
        return [_trace_candidate(x) for x in candidate]
    if isinstance(candidate, set):
        return sorted(
            (_trace_candidate(x) for x in candidate),
            key=lambda x: json.dumps(x, sort_keys=True, default=str),
        )
    data = getattr(candidate, "__dict__", None)
    if isinstance(data, dict):
        return {"type": type(candidate).__name__, "fields": _trace_candidate(data)}
    return {"type": type(candidate).__name__, "repr": repr(candidate)}


def save_search_trace(trace: SearchTrace[object], path: str | Path) -> str:
    payload = {
        "spent": trace.spent,
        "evaluations": trace.evaluations,
        "stopped_reason": trace.stopped_reason,
        "unique_candidates": trace.unique_candidates,
        "best_fingerprint": canonical_fingerprint(trace.best),
        "records": [
            {
                "fingerprint": r.fingerprint,
                "candidate": _trace_candidate(r.candidate),
                "parent": r.parent,
                "depth": r.depth,
                "fidelity": r.fidelity,
                "status": r.status,
                "visits": r.visits,
                "failures": r.failures,
                "score": {
                    "primary": r.score.primary,
                    "validity": r.score.validity,
                    "cost": r.score.cost,
                    "secondary": r.score.secondary,
                },
            }
            for r in trace.records
        ],
    }
    text = json.dumps(payload, sort_keys=True, indent=2)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return text
