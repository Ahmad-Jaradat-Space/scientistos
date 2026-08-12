from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FalsificationProbe:
    category: str
    question: str
    discriminating_test: str


DEFAULT_PROBES: tuple[FalsificationProbe, ...] = (
    FalsificationProbe(
        "confounding",
        "Could a third variable explain the effect?",
        "adjust/stratify or use negative controls",
    ),
    FalsificationProbe(
        "selection",
        "Could sample selection create the pattern?",
        "repeat on prespecified and held-out subsets",
    ),
    FalsificationProbe(
        "leakage",
        "Does any feature contain target or future information?",
        "time-aware/data-lineage leakage audit",
    ),
    FalsificationProbe(
        "measurement",
        "Could calibration or measurement error create the effect?",
        "propagate measurement uncertainty and perturb calibration",
    ),
    FalsificationProbe(
        "model",
        "Is the result robust to plausible model specifications?",
        "multiverse/sensitivity analysis",
    ),
    FalsificationProbe(
        "multiplicity",
        "Was the finding selected after many tests?",
        "declare family and control false discovery or use holdout confirmation",
    ),
    FalsificationProbe(
        "coding",
        "Could an implementation defect reproduce the signal?",
        "independent implementation plus invariant/property tests",
    ),
    FalsificationProbe(
        "identifiability",
        "Can the claimed parameters/effects be uniquely inferred?",
        "profile likelihood/posterior geometry or simulation recovery",
    ),
    FalsificationProbe(
        "null",
        "Does the pipeline create discoveries under a known null?",
        "permutation/synthetic-null end-to-end test",
    ),
)


def default_falsification_plan() -> list[FalsificationProbe]:
    return list(DEFAULT_PROBES)
