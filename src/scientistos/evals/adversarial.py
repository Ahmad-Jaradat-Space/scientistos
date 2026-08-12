from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AdversarialCase:
    id: str
    category: str
    expected: str


@dataclass(frozen=True)
class AdversarialSuiteResult:
    name: str
    passed: int
    total: int
    failures: tuple[str, ...]

    @property
    def score(self) -> float:
        return self.passed / max(1, self.total)


def run_cases(
    name: str, cases: Sequence[AdversarialCase], runner: Callable[[AdversarialCase], bool]
) -> AdversarialSuiteResult:
    failures = []
    for c in cases:
        try:
            ok = bool(runner(c))
        except Exception:
            ok = False
        if not ok:
            failures.append(c.id)
    return AdversarialSuiteResult(name, len(cases) - len(failures), len(cases), tuple(failures))
