import sqlite3

from scientistos.models import NodeType, RelationType, ResearchQuestion
from scientistos.store import GraphStore


def test_store_is_immutable_and_chain_verifies(tmp_path):
    store = GraphStore(tmp_path / "x.db")
    a = ResearchQuestion(question="A?")
    b = ResearchQuestion(question="B?")
    store.put_node(NodeType.RESEARCH_QUESTION, a)
    store.put_node(NodeType.RESEARCH_QUESTION, b)
    store.add_edge(a.id, RelationType.MOTIVATES, b.id)
    assert store.verify_event_chain() == (True, None)
    assert store.neighbors(a.id)[0]["dst"] == b.id

    try:
        store.put_node(NodeType.RESEARCH_QUESTION, a)
    except ValueError as exc:
        assert "immutable" in str(exc)
    else:
        raise AssertionError("duplicate scientific node should be rejected")


def test_event_chain_detects_tampering(tmp_path):
    path = tmp_path / "x.db"
    store = GraphStore(path)
    store.put_node(NodeType.RESEARCH_QUESTION, ResearchQuestion(question="A?"))
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE events SET payload_json='{}' WHERE seq=1")
        conn.commit()
    ok, error = store.verify_event_chain()
    assert not ok
    assert error and "hash mismatch" in error


def test_snapshot_and_graph_digest(tmp_path):
    store = GraphStore(tmp_path / "g.db")
    node = ResearchQuestion(question="q")
    store.put_node(NodeType.RESEARCH_QUESTION, node)
    digest1 = store.graph_digest()
    path = store.export_snapshot(tmp_path / "snapshot.json")
    assert path.exists()
    assert store.event_chain_head() != "GENESIS"
    assert digest1 == store.graph_digest()
