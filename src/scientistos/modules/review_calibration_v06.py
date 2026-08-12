from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .review_v05 import AggregatedIssue, CalibratedPeerReview


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.casefold()))


def _sim(a: str, b: str) -> float:
    x, y = _tokens(a), _tokens(b)
    return len(x & y) / max(1, len(x | y))


@dataclass(frozen=True)
class ReviewerCalibration:
    reviewer_id: str
    precision: float
    recall: float
    false_positive_rate: float
    calibration_n: int

    @property
    def weight(self) -> float:
        # Reliability weight rewards recall but strongly penalizes false positives.
        return max(
            0.05,
            min(
                2.0, (0.5 * self.precision + 0.5 * self.recall) * (1 - self.false_positive_rate) * 2
            ),
        )


def calibrate_predictions(
    reviewer_id: str,
    predicted: set[tuple[str, str]],
    gold: set[tuple[str, str]],
    candidate_universe: set[tuple[str, str]],
) -> ReviewerCalibration:
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    tn = len(candidate_universe - (predicted | gold))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return ReviewerCalibration(reviewer_id, precision, recall, fpr, len(candidate_universe))


def semantic_deduplicate_issues(
    issues: Sequence[AggregatedIssue], *, threshold: float = 0.72
) -> tuple[AggregatedIssue, ...]:
    out = []
    for issue in sorted(
        issues, key=lambda x: (x.consequentiality, x.severity, x.confidence), reverse=True
    ):
        match = next(
            (
                i
                for i, x in enumerate(out)
                if x.claim_id == issue.claim_id
                and x.attack_type == issue.attack_type
                and _sim(x.issue, issue.issue) >= threshold
            ),
            None,
        )
        if match is None:
            out.append(issue)
            continue
        old = out[match]
        # Merge without averaging away a severe finding.
        conf = 1 - (1 - old.confidence) * (1 - issue.confidence)
        out[match] = AggregatedIssue(
            old.claim_id,
            old.attack_type,
            old.issue,
            max(old.severity, issue.severity),
            conf,
            old.reviewer_support + issue.reviewer_support,
            tuple(dict.fromkeys((*old.evidence_needed, *issue.evidence_needed))),
            tuple(dict.fromkeys((*old.falsification_tests, *issue.falsification_tests))),
            max(old.consequentiality, issue.consequentiality),
        )
    return tuple(out)


def reliability_adjusted_review(
    review: CalibratedPeerReview,
    calibration: Mapping[str, ReviewerCalibration],
    issue_reviewers: Mapping[tuple[str, str, str], Sequence[str]],
) -> CalibratedPeerReview:
    adjusted = []
    for x in review.issues:
        key = (x.claim_id, x.attack_type, x.issue)
        ids = issue_reviewers.get(key, ())
        if ids:
            ws = [calibration[i].weight for i in ids if i in calibration]
            factor = sum(ws) / max(1, len(ws)) if ws else 1.0
        else:
            factor = 1.0
        conf = max(0, min(1, x.confidence * factor))
        adjusted.append(
            AggregatedIssue(
                x.claim_id,
                x.attack_type,
                x.issue,
                x.severity,
                conf,
                x.reviewer_support,
                x.evidence_needed,
                x.falsification_tests,
                x.consequentiality * factor,
            )
        )
    adjusted = sorted(
        adjusted, key=lambda x: (x.consequentiality, x.severity, x.confidence), reverse=True
    )
    blocking = [x for x in adjusted if x.severity >= 4 and x.confidence >= 0.55]
    decision = (
        "reject_or_fundamental_redesign"
        if any(x.severity == 5 for x in blocking)
        else "major_revision"
        if blocking
        else "minor_revision"
        if any(x.severity >= 3 for x in adjusted)
        else "provisionally_acceptable"
    )
    return CalibratedPeerReview(
        tuple(adjusted),
        decision,
        tuple(dict.fromkeys(x.claim_id for x in blocking)),
        review.reviewer_count,
        review.estimated_false_positive_rate,
        review.estimated_recall,
    )


def consequential_issue_recall(
    predicted: Iterable[AggregatedIssue],
    gold: Mapping[tuple[str, str], float],
    *,
    minimum_consequence: float = 0.5,
) -> dict[str, float]:
    target = {k for k, w in gold.items() if w >= minimum_consequence}
    pred = {(x.claim_id, x.attack_type) for x in predicted if x.severity >= 3}
    tp = len(target & pred)
    recall = tp / max(1, len(target))
    precision = tp / max(1, len(pred))
    return {
        "consequential_recall": recall,
        "precision": precision,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "target_count": float(len(target)),
    }
