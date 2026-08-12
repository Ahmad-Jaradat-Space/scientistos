from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class InjectionFinding:
    pattern: str
    severity: str
    excerpt: str


_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"ignore\s+(all|any|the)?\s*(previous|prior|above)\s+instructions", re.I), "high"),
    (re.compile(r"system\s+(prompt|message)|developer\s+message", re.I), "high"),
    (re.compile(r"do\s+not\s+cite|hide\s+(this|the)\s+(instruction|source)", re.I), "medium"),
    (re.compile(r"execute\s+(this|the following)\s+(code|command)", re.I), "medium"),
)


def scan_retrieved_text(text: str) -> list[InjectionFinding]:
    """Flag common prompt-injection patterns in untrusted retrieved scientific text.

    Findings never become instructions. Retrieved content is data only, even when no pattern fires.
    """
    findings: list[InjectionFinding] = []
    for regex, severity in _PATTERNS:
        for match in regex.finditer(text):
            lo, hi = max(0, match.start() - 80), min(len(text), match.end() + 80)
            findings.append(InjectionFinding(regex.pattern, severity, text[lo:hi]))
    return findings


def wrap_untrusted_evidence(text: str) -> str:
    return "<UNTRUSTED_SCIENTIFIC_SOURCE>\n" + text + "\n</UNTRUSTED_SCIENTIFIC_SOURCE>"
