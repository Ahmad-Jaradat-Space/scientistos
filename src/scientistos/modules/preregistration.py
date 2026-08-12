from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Preregistration:
    research_question: str
    hypotheses: tuple[str, ...]
    primary_outcomes: tuple[str, ...]
    analysis_plan_hash: str
    exclusion_rules: tuple[str, ...]
    stopping_rule: str
    confirmatory: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def digest(self) -> str:
        body = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()


def write_preregistration(path: str | Path, prereg: Preregistration) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **asdict(prereg),
        "digest": prereg.digest,
        "schema": "scientistos-preregistration/0.2",
    }
    p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return p
