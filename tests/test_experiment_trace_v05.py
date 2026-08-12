import json
from dataclasses import dataclass

from scientistos.modules.experiment_search import ObjectiveScore
from scientistos.modules.experiment_search_v05 import (
    CandidateRecord,
    SearchTrace,
    save_search_trace,
)


@dataclass
class Candidate:
    name: str
    code: str


def test_search_trace_preserves_candidate_content(tmp_path):
    c = Candidate("trial", "print(42)")
    score = ObjectiveScore(primary=1.0, validity=0.9, cost=0.1)
    rec = CandidateRecord(c, "fp", None, 0, 1, score)
    trace = SearchTrace(c, score, (rec,), 0.1, 1, "done", 1)
    p = tmp_path / "trace.json"
    save_search_trace(trace, p)
    data = json.loads(p.read_text())
    assert data["records"][0]["candidate"]["code"] == "print(42)"
    assert data["best_fingerprint"]
