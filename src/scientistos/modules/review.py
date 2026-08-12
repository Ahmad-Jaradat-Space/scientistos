from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ReviewDimension(StrEnum):
    NOVELTY = "novelty"
    METHODOLOGY = "methodology"
    STATISTICS = "statistics"
    EVIDENCE = "evidence"
    REPRODUCIBILITY = "reproducibility"
    MEASUREMENT = "measurement"
    INTERPRETATION = "interpretation"
    JOURNAL_FIT = "journal_fit"
    SECURITY = "security"
    CAUSAL_INFERENCE = "causal_inference"
    FIGURE_FIDELITY = "figure_fidelity"
    REPORTING = "reporting"


@dataclass(frozen=True)
class ReviewFinding:
    dimension: ReviewDimension
    severity: int  # 1 minor ... 5 fatal
    claim_or_location: str
    problem: str
    evidence: str
    required_action: str
    confidence: float

    def __post_init__(self) -> None:
        if not 1 <= self.severity <= 5:
            raise ValueError("severity must be 1..5")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")


@dataclass(frozen=True)
class ReviewReport:
    findings: tuple[ReviewFinding, ...]
    reviewer_model: str
    reviewer_family: str
    blinded_to_author: bool = True
    decision: str = "undecided"

    @property
    def blocking(self) -> tuple[ReviewFinding, ...]:
        return tuple(f for f in self.findings if f.severity >= 4 and f.confidence >= 0.6)


def dimensions_for_project(
    *,
    has_empirical_results: bool,
    has_code: bool,
    target_journal: bool,
    has_causal_claims: bool = False,
    has_figures: bool = False,
) -> tuple[ReviewDimension, ...]:
    dims = [
        ReviewDimension.NOVELTY,
        ReviewDimension.METHODOLOGY,
        ReviewDimension.EVIDENCE,
        ReviewDimension.INTERPRETATION,
    ]
    if has_empirical_results:
        dims.extend([ReviewDimension.STATISTICS, ReviewDimension.MEASUREMENT])
    if has_code:
        dims.append(ReviewDimension.REPRODUCIBILITY)
    if has_causal_claims:
        dims.append(ReviewDimension.CAUSAL_INFERENCE)
    if has_figures:
        dims.append(ReviewDimension.FIGURE_FIDELITY)
    if target_journal:
        dims.append(ReviewDimension.JOURNAL_FIT)
    return tuple(dict.fromkeys(dims))
