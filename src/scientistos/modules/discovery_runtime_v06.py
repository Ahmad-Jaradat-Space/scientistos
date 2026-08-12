from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class WorkState(str, Enum):
    READY = "ready"
    LEASED = "leased"
    DONE = "done"
    FAILED = "failed"
    DEAD = "dead"


@dataclass
class WorkItem:
    work_id: str
    kind: str
    payload: dict[str, Any]
    priority: float = 0.0
    state: WorkState = WorkState.READY
    attempts: int = 0
    leased_until: float = 0.0
    last_error: str | None = None
    result: dict[str, Any] | None = None


class EventSourcedWorkQueue:
    """Durable lease-based queue for multi-hour/day research runs with crash recovery."""

    def __init__(self, path: str | Path, max_attempts: int = 3):
        self.path = Path(path)
        self.max_attempts = max_attempts
        self.items: dict[str, WorkItem] = {}
        if self.path.exists():
            self._replay()

    def _append(self, event: dict[str, Any]):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
        self._apply(event)

    def _apply(self, e):
        op = e["op"]
        wid = e["work_id"]
        if op == "add":
            self.items[wid] = WorkItem(wid, e["kind"], e["payload"], e["priority"])
        elif op == "lease":
            x = self.items[wid]
            x.state = WorkState.LEASED
            x.attempts += 1
            x.leased_until = e["leased_until"]
        elif op == "done":
            x = self.items[wid]
            x.state = WorkState.DONE
            x.result = e["result"]
            x.leased_until = 0
        elif op == "fail":
            x = self.items[wid]
            x.last_error = e["error"]
            x.leased_until = 0
            x.state = WorkState.DEAD if x.attempts >= self.max_attempts else WorkState.READY
        elif op == "requeue":
            x = self.items[wid]
            x.state = WorkState.READY
            x.leased_until = 0

    def _replay(self):
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self._apply(json.loads(line))
        self.recover_expired()

    def add(self, kind, payload, priority=0.0, work_id=None):
        wid = (
            work_id
            or hashlib.sha256(
                json.dumps([kind, payload, time.time_ns()], sort_keys=True).encode()
            ).hexdigest()[:16]
        )
        if wid in self.items:
            raise ValueError("duplicate work_id")
        self._append(
            {
                "op": "add",
                "work_id": wid,
                "kind": kind,
                "payload": payload,
                "priority": float(priority),
            }
        )
        return wid

    def lease(self, lease_seconds=300.0, now=None):
        now = time.time() if now is None else now
        self.recover_expired(now)
        ready = [x for x in self.items.values() if x.state == WorkState.READY]
        if not ready:
            return None
        x = max(ready, key=lambda i: (i.priority, -i.attempts, i.work_id))
        self._append({"op": "lease", "work_id": x.work_id, "leased_until": now + lease_seconds})
        return x

    def done(self, work_id, result):
        self._append({"op": "done", "work_id": work_id, "result": result})

    def fail(self, work_id, error):
        self._append({"op": "fail", "work_id": work_id, "error": str(error)})

    def recover_expired(self, now=None):
        now = time.time() if now is None else now
        for x in list(self.items.values()):
            if x.state == WorkState.LEASED and x.leased_until <= now:
                self._append({"op": "requeue", "work_id": x.work_id})

    def summary(self):
        return {s.value: sum(x.state == s for x in self.items.values()) for s in WorkState}


@dataclass(frozen=True)
class BranchRecord:
    branch_id: str
    score: float
    uncertainty: float
    novelty: float
    failures: int = 0
    dormant: bool = False


def resurrection_candidates(
    branches: list[BranchRecord], *, min_novelty=0.5, max_failures=3, limit=3
):
    """Resurrect informative dormant branches when uncertainty/novelty remains high."""
    eligible = [
        b for b in branches if b.dormant and b.novelty >= min_novelty and b.failures < max_failures
    ]
    eligible.sort(key=lambda b: (b.uncertainty * b.novelty, -b.failures, b.score), reverse=True)
    return tuple(eligible[:limit])
