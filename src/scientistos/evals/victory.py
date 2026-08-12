from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from .engineering_v06 import engineering_ready_mapping
from .parity import ExternalBenchmarkRecord, PairedParityResult, paired_parity


class VictoryState(StrEnum):
    BLOCKED = "blocked"
    ENGINEERED = "engineered"
    PARITY_PROVEN = "parity_proven"
    SUPERIORITY_PROVEN = "superiority_proven"


@dataclass(frozen=True)
class VictoryCriterion:
    capability: str
    baseline: str
    benchmarks: tuple[str, ...]
    higher_is_better: bool = True
    noninferiority_margin: float = 0.0
    require_superiority: bool = True
    require_blind_adjudication: bool = False


@dataclass(frozen=True)
class VictoryCell:
    criterion: VictoryCriterion
    engineering_ready: bool
    state: VictoryState
    comparisons: tuple[PairedParityResult, ...]
    blockers: tuple[str, ...]


MISSION: tuple[VictoryCriterion, ...] = (
    VictoryCriterion(
        "experiment_search", "strongest ResearchGym/AIRS baseline", ("researchgym", "airs_bench")
    ),
    VictoryCriterion(
        "literature_retrieval", "PaperQA2", ("autoresearchbench", "astabench_literature")
    ),
    VictoryCriterion(
        "multimodal_rag", "PaperQA2/MRAG leader", ("chart_mrag", "unidoc_bench", "papermind")
    ),
    VictoryCriterion(
        "statistical_breadth",
        "Open Scholar + expert scripts",
        ("astabench_analysis", "seeded_statistics"),
        noninferiority_margin=0.0,
        require_superiority=False,
    ),
    VictoryCriterion(
        "causal_inference", "CausalGame causal-agent leader", ("causalgame", "seeded_causal")
    ),
    VictoryCriterion(
        "manuscript_generation",
        "PaperOrchestra",
        ("paperwritingbench",),
        require_blind_adjudication=True,
    ),
    VictoryCriterion(
        "peer_review", "ARS/ReviewGrounder/R3", ("reviewbench",), require_blind_adjudication=True
    ),
    VictoryCriterion(
        "figure_generation",
        "PaperBanana",
        ("paperbanana_bench", "fepbench"),
        require_blind_adjudication=True,
    ),
    VictoryCriterion(
        "autonomous_discovery",
        "AI Scientist-v2/Robin",
        ("researchclawbench", "researchgym", "sciagentarena"),
    ),
)


def _find_pairs(
    records: Sequence[ExternalBenchmarkRecord], capability: str, benchmark: str
) -> list[tuple[ExternalBenchmarkRecord, ExternalBenchmarkRecord]]:
    treatments = [
        r
        for r in records
        if r.capability == capability
        and r.benchmark == benchmark
        and r.scaffold.casefold() == "scientistos"
    ]
    controls = [
        r
        for r in records
        if r.capability == capability
        and r.benchmark == benchmark
        and r.scaffold.casefold() != "scientistos"
    ]
    pairs: list[tuple[ExternalBenchmarkRecord, ExternalBenchmarkRecord]] = []
    for t in treatments:
        for c in controls:
            if (
                t.model == c.model
                and len(t.scores) == len(c.scores)
                and t.comparison_fingerprint
                and c.comparison_fingerprint
                and t.comparison_fingerprint == c.comparison_fingerprint
            ):
                pairs.append((t, c))
    return pairs


def evaluate_victory_cell(
    criterion: VictoryCriterion,
    *,
    engineering_ready: bool,
    records: Sequence[ExternalBenchmarkRecord],
) -> VictoryCell:
    if not engineering_ready:
        return VictoryCell(
            criterion, False, VictoryState.BLOCKED, (), ("engineering gate not ready",)
        )

    comparisons: list[PairedParityResult] = []
    blockers: list[str] = []
    for benchmark in criterion.benchmarks:
        pairs = _find_pairs(records, criterion.capability, benchmark)
        if not pairs:
            blockers.append(f"missing matched ScientistOS/control pair for {benchmark}")
            continue
        benchmark_results: list[PairedParityResult] = []
        for t, c in pairs:
            if criterion.require_blind_adjudication and not (
                t.blind_adjudication and c.blind_adjudication
            ):
                continue
            try:
                result = paired_parity(
                    t,
                    c,
                    noninferiority_margin=criterion.noninferiority_margin,
                    higher_is_better=criterion.higher_is_better,
                )
            except ValueError:
                continue
            benchmark_results.append(result)
        if not benchmark_results:
            blockers.append(f"no admissible paired comparison for {benchmark}")
        else:
            # Keep the most conservative admissible comparison for this benchmark: lowest lower CI.
            comparisons.append(min(benchmark_results, key=lambda r: r.ci95[0]))

    if not comparisons:
        return VictoryCell(criterion, True, VictoryState.ENGINEERED, (), tuple(blockers))

    all_noninferior = all(r.noninferior for r in comparisons)
    all_superior = all(r.superior for r in comparisons)
    if criterion.require_superiority and all_superior and not blockers:
        state = VictoryState.SUPERIORITY_PROVEN
    elif not criterion.require_superiority and all_noninferior and not blockers:
        state = VictoryState.SUPERIORITY_PROVEN if all_superior else VictoryState.PARITY_PROVEN
    elif all_noninferior and not blockers:
        state = VictoryState.PARITY_PROVEN
    else:
        state = VictoryState.ENGINEERED
    return VictoryCell(criterion, True, state, tuple(comparisons), tuple(blockers))


def mission_status(
    *, engineering: Mapping[str, bool], records: Sequence[ExternalBenchmarkRecord]
) -> tuple[VictoryCell, ...]:
    return tuple(
        evaluate_victory_cell(
            criterion,
            engineering_ready=bool(engineering.get(criterion.capability, False)),
            records=records,
        )
        for criterion in MISSION
    )


def mission_complete(cells: Iterable[VictoryCell]) -> bool:
    """Return True only when every capability satisfies the user's victory criterion.

    Most rows require statistically supported superiority. Statistical breadth is explicitly a
    >= target, so matched non-inferiority/parity is sufficient for that row.
    """
    cells = tuple(cells)
    if not cells:
        return False
    for cell in cells:
        if cell.criterion.require_superiority:
            if cell.state != VictoryState.SUPERIORITY_PROVEN:
                return False
        elif cell.state not in {VictoryState.PARITY_PROVEN, VictoryState.SUPERIORITY_PROVEN}:
            return False
    return True


ENGINEERING_READY: Mapping[str, bool] = engineering_ready_mapping()
