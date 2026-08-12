import json

from scientistos.evals.external import ADAPTERS


def test_external_adapter(tmp_path):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"scores": [70, 71, 72]}))
    r = ADAPTERS["causalgame"].ingest_scores(tmp_path, model="m", scaffold="s")
    assert r.scores == (70.0, 71.0, 72.0)
