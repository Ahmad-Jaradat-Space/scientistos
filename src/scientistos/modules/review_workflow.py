from __future__ import annotations

from dataclasses import dataclass

from .review import ReviewFinding, ReviewReport


@dataclass(frozen=True)
class ReviewRound:
    round_id: int
    reports: tuple[ReviewReport, ...]
    author_responses: dict[str, str]
    resolved_finding_keys: tuple[str, ...]


@dataclass(frozen=True)
class EditorialSynthesis:
    decision: str
    blocking: tuple[ReviewFinding, ...]
    disagreements: tuple[str, ...]
    traceability: tuple[tuple[str, str], ...]


def finding_key(f: ReviewFinding) -> str:
    return f"{f.dimension.value}|{f.claim_or_location}|{f.problem}".casefold()


def synthesize_review_round(
    reports: tuple[ReviewReport, ...], previous: ReviewRound | None = None
) -> EditorialSynthesis:
    all_findings = [f for r in reports for f in r.findings]
    blocking = tuple(f for f in all_findings if f.severity >= 4 and f.confidence >= 0.5)
    by_location: dict[str, set[str]] = {}
    for f in all_findings:
        by_location.setdefault(f.claim_or_location, set()).add(f.dimension.value)
    disagreements = tuple(sorted(loc for loc, dims in by_location.items() if len(dims) > 1))
    if any(f.severity >= 5 for f in blocking):
        decision = "major_revision"
    elif blocking:
        decision = "minor_or_major_revision"
    else:
        decision = "provisionally_acceptable"
    trace: list[tuple[str, str]] = []
    if previous:
        resolved = set(previous.resolved_finding_keys)
        for f in all_findings:
            trace.append(
                (finding_key(f), "regressed" if finding_key(f) in resolved else "new_or_residual")
            )
    return EditorialSynthesis(decision, blocking, disagreements, tuple(trace))
