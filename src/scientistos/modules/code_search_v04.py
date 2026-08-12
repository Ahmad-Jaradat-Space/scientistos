from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..providers.base import ModelProvider
from ..sandbox.base import Sandbox
from .experiment_search import ObjectiveScore
from .reproducibility import sha256_text


@dataclass(frozen=True)
class CodeCandidate:
    candidate_id: str
    code: str
    rationale: str
    parent_id: str | None = None

    @property
    def digest(self) -> str:
        return sha256_text(self.code)


class LLMCodeMutator:
    """Generate bounded code mutations for objective experiment search."""

    def __init__(self, provider: ModelProvider):
        self.provider = provider

    async def mutate(self, parent: CodeCandidate, n: int = 3) -> list[CodeCandidate]:
        raw = await self.provider.complete(
            system=(
                "Propose bounded scientific-code mutations. Return STRICT JSON {candidates:[{id:str,code:str,rationale:str}]}. "
                "Preserve the evaluation interface, do not alter benchmark labels/test data, and do not disable safety or validation checks."
            ),
            user=json.dumps(
                {
                    "parent_id": parent.candidate_id,
                    "code": parent.code,
                    "rationale": parent.rationale,
                    "count": n,
                },
                sort_keys=True,
            ),
            temperature=0.0,
        )
        v = raw.strip()
        if v.startswith("```"):
            v = "\n".join(v.splitlines()[1:-1]).strip()
        p = json.loads(v)
        out = []
        for row in p.get("candidates", [])[:n]:
            code = str(row["code"])
            if not code.strip():
                continue
            out.append(
                CodeCandidate(str(row["id"]), code, str(row["rationale"]), parent.candidate_id)
            )
        if not out:
            raise ValueError("mutator returned no candidates")
        return out


@dataclass(frozen=True)
class ObjectiveContract:
    command: tuple[str, ...]
    metrics_file: str = "metrics.json"
    primary_metric: str = "score"
    higher_is_better: bool = True
    validity_key: str = "validity"
    cost_key: str = "cost"


class SandboxCodeEvaluator:
    """Execute candidate code in a sandbox and score only declared machine-readable metrics."""

    def __init__(
        self, sandbox: Sandbox, contract: ObjectiveContract, *, code_path: str = "candidate.py"
    ):
        self.sandbox = sandbox
        self.contract = contract
        self.code_path = code_path

    def evaluate(self, candidate: CodeCandidate, workspace: str | Path) -> ObjectiveScore:
        root = Path(workspace)
        root.mkdir(parents=True, exist_ok=True)
        (root / self.code_path).write_text(candidate.code, encoding="utf-8")
        result = self.sandbox.run(list(self.contract.command), root)
        if result.exit_code != 0:
            raise RuntimeError(f"candidate execution failed: {result.stderr[-500:]}")
        p = root / self.contract.metrics_file
        if not p.exists():
            # Support score payload as final stdout line for benchmark harnesses.
            lines = [x.strip() for x in result.stdout.splitlines() if x.strip()]
            if not lines:
                raise ValueError("no objective metrics emitted")
            metrics = json.loads(lines[-1])
        else:
            metrics = json.loads(p.read_text(encoding="utf-8"))
        raw = float(metrics[self.contract.primary_metric])
        primary = raw if self.contract.higher_is_better else -raw
        validity = float(metrics.get(self.contract.validity_key, 1.0))
        cost = float(metrics.get(self.contract.cost_key, 0.0))
        secondary = {
            k: float(v)
            for k, v in metrics.items()
            if k
            not in {
                self.contract.primary_metric,
                self.contract.validity_key,
                self.contract.cost_key,
            }
            and isinstance(v, (int, float))
        }
        secondary["candidate_digest_int"] = float(int(candidate.digest[:12], 16))
        return ObjectiveScore(primary, validity, cost, secondary)
