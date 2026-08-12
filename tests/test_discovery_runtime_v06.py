from scientistos.modules.discovery_runtime_v06 import *


def test_queue_recovery(tmp_path):
    p = tmp_path / "events.jsonl"
    q = EventSourcedWorkQueue(p)
    wid = q.add("exp", {"x": 1}, priority=2)
    x = q.lease(lease_seconds=1, now=10)
    assert x.work_id == wid
    q.recover_expired(now=12)
    assert q.items[wid].state == WorkState.READY
    q.lease(now=13)
    q.done(wid, {"score": 1})
    assert q.summary()["done"] == 1
    q2 = EventSourcedWorkQueue(p)
    assert q2.items[wid].state == WorkState.DONE


def test_resurrection():
    b = [BranchRecord("a", 0, 0.9, 0.9, 1, True), BranchRecord("b", 2, 0.1, 0.9, 0, True)]
    assert resurrection_candidates(b)[0].branch_id == "a"
