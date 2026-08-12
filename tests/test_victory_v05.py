from scientistos.evals.parity import ExternalBenchmarkRecord
from scientistos.evals.victory import (
    MISSION,
    VictoryState,
    evaluate_victory_cell,
    mission_complete,
    mission_status,
)


def rec(cap, bench, scaffold, scores, blind=False):
    return ExternalBenchmarkRecord(
        cap, bench, "same-model", scaffold, tuple(scores), True, True, blind, "matched-fingerprint"
    )


def test_superiority_requires_every_benchmark_and_ci_above_zero():
    crit = next(x for x in MISSION if x.capability == "causal_inference")
    rows = [
        rec("causal_inference", "causalgame", "scientistos", [75, 76, 77, 76, 75]),
        rec("causal_inference", "causalgame", "leader", [68, 68, 69, 67, 68]),
        rec("causal_inference", "seeded_causal", "scientistos", [0.91, 0.92, 0.93, 0.92, 0.91]),
        rec("causal_inference", "seeded_causal", "leader", [0.80, 0.81, 0.79, 0.80, 0.81]),
    ]
    cell = evaluate_victory_cell(crit, engineering_ready=True, records=rows)
    assert cell.state == VictoryState.SUPERIORITY_PROVEN
    assert not cell.blockers


def test_missing_benchmark_blocks_green():
    crit = next(x for x in MISSION if x.capability == "causal_inference")
    rows = [
        rec("causal_inference", "causalgame", "scientistos", [75, 76, 77]),
        rec("causal_inference", "causalgame", "leader", [68, 68, 69]),
    ]
    cell = evaluate_victory_cell(crit, engineering_ready=True, records=rows)
    assert cell.state == VictoryState.ENGINEERED
    assert any("seeded_causal" in x for x in cell.blockers)


def test_blind_subjective_comparison_required():
    crit = next(x for x in MISSION if x.capability == "manuscript_generation")
    rows = [
        rec("manuscript_generation", "paperwritingbench", "scientistos", [0.8, 0.82, 0.81]),
        rec("manuscript_generation", "paperwritingbench", "PaperOrchestra", [0.7, 0.71, 0.69]),
    ]
    cell = evaluate_victory_cell(crit, engineering_ready=True, records=rows)
    assert cell.state == VictoryState.ENGINEERED
    rows = [
        rec("manuscript_generation", "paperwritingbench", "scientistos", [0.8, 0.82, 0.81], True),
        rec(
            "manuscript_generation", "paperwritingbench", "PaperOrchestra", [0.7, 0.71, 0.69], True
        ),
    ]
    cell = evaluate_victory_cell(crit, engineering_ready=True, records=rows)
    assert cell.state == VictoryState.SUPERIORITY_PROVEN


def test_mission_is_not_complete_from_engineering_alone():
    cells = mission_status(engineering={x.capability: True for x in MISSION}, records=[])
    assert all(c.state == VictoryState.ENGINEERED for c in cells)
    assert not mission_complete(cells)


def test_unmatched_environment_fingerprint_cannot_prove_victory():
    crit = next(x for x in MISSION if x.capability == "causal_inference")
    t = ExternalBenchmarkRecord(
        "causal_inference",
        "causalgame",
        "same-model",
        "scientistos",
        (75, 76, 77),
        True,
        True,
        False,
        "A",
    )
    c = ExternalBenchmarkRecord(
        "causal_inference",
        "causalgame",
        "same-model",
        "leader",
        (68, 68, 69),
        True,
        True,
        False,
        "B",
    )
    cell = evaluate_victory_cell(crit, engineering_ready=True, records=[t, c])
    assert cell.state == VictoryState.ENGINEERED
    assert any("causalgame" in x for x in cell.blockers)


def test_statistical_breadth_parity_satisfies_its_greater_or_equal_mission_target():
    crit = next(x for x in MISSION if x.capability == "statistical_breadth")
    rows = []
    for bench in crit.benchmarks:
        rows.extend(
            [
                rec("statistical_breadth", bench, "scientistos", [0.8, 0.81, 0.79, 0.8, 0.8]),
                rec("statistical_breadth", bench, "leader", [0.8, 0.81, 0.79, 0.8, 0.8]),
            ]
        )
    cell = evaluate_victory_cell(crit, engineering_ready=True, records=rows)
    assert cell.state == VictoryState.PARITY_PROVEN
    # A complete mission accepts parity on this row because the user specified ScientistOS >= Open Scholar.
    assert mission_complete([cell])
