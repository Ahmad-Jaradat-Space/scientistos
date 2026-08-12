import json
from pathlib import Path

from scientistos.modules.code_search_v04 import (
    CodeCandidate,
    LLMCodeMutator,
    ObjectiveContract,
    SandboxCodeEvaluator,
)
from scientistos.sandbox.base import ExecutionResult


class S:
    def run(self, command, workspace, timeout_seconds=900):
        code = (workspace / "candidate.py").read_text()
        score = float(code.strip().split("=")[-1])
        (workspace / "metrics.json").write_text(
            json.dumps({"score": score, "validity": 1.0, "cost": 0.5})
        )
        return ExecutionResult(tuple(command), 0, "", "", "fake")


class P:
    async def complete(self, **kw):
        return json.dumps({"candidates": [{"id": "c2", "code": "score=2", "rationale": "improve"}]})


def test_code_evaluator(tmp_path: Path):
    e = SandboxCodeEvaluator(S(), ObjectiveContract(("python", "candidate.py")))
    s = e.evaluate(CodeCandidate("c1", "score=3", "r"), tmp_path)
    assert s.primary == 3 and s.cost == 0.5


def test_mutator():
    import asyncio

    async def go():
        rows = await LLMCodeMutator(P()).mutate(CodeCandidate("c1", "score=1", "r"), 1)
        assert rows[0].parent_id == "c1"

    asyncio.run(go())
