import json

from scientistos.mcp_server import TOOL_SCHEMAS, handle


def call(name, arguments):
    response = handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    result = response["result"]
    return json.loads(result["content"][0]["text"]), result["isError"]


def test_initialize_echoes_client_protocol_version():
    response = handle(
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert response["result"]["protocolVersion"] == "2024-11-05"
    assert response["result"]["serverInfo"]["name"] == "scientistos"


def test_notifications_get_no_response():
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_unknown_method_is_a_protocol_error():
    response = handle({"jsonrpc": "2.0", "id": 2, "method": "nope"})
    assert response["error"]["code"] == -32601


def test_every_tool_schema_is_well_formed():
    assert (
        handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
        == TOOL_SCHEMAS
    )
    for tool in TOOL_SCHEMAS:
        assert tool["name"] and tool["description"]
        assert tool["inputSchema"]["type"] == "object"
        for required in tool["inputSchema"].get("required", []):
            assert required in tool["inputSchema"]["properties"]


def test_unknown_tool_is_rejected():
    response = handle(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "no_such_tool"}}
    )
    assert response["error"]["code"] == -32602


def test_evidence_first_round_trip(tmp_path):
    db = str(tmp_path / "research.db")

    rq, err = call("research_init", {"question": "Does X explain Y?", "db": db})
    assert not err

    source, err = call("add_source", {"title": "Prior work", "doi": "10.x/y", "db": db})
    assert not err

    evidence, err = call(
        "add_evidence",
        {
            "source_id": source["id"],
            "locator": "p. 3",
            "excerpt": "verbatim",
            "summary": "Prior work reports an association.",
            "relevance": 0.9,
            "support": 0.8,
            "existence": True,
            "locator_verified": True,
            "entailment": True,
            "scope_match": True,
            "checked_by": "test",
            "db": db,
        },
    )
    assert not err and evidence["fully_verified"]

    hypothesis, err = call(
        "register_hypothesis",
        {
            "question_id": rq["id"],
            "statement": "X contributes to Y",
            "predictions": ["Y rises with X"],
            "db": db,
        },
    )
    assert not err

    _, err = call(
        "add_assumption",
        {"target_id": hypothesis["id"], "statement": "measurement is unbiased", "db": db},
    )
    assert not err

    claim, err = call(
        "register_claim",
        {
            "statement": "X is associated with Y",
            "level": "E1",
            "confidence": 0.7,
            "evidence_ids": [evidence["id"]],
            "db": db,
        },
    )
    assert not err and claim["level"] == "E1"

    integrity, err = call("research_integrity", {"db": db})
    assert not err and integrity["passed"]

    store, err = call("research_verify_store", {"db": db})
    assert not err and store["passed"]

    status, err = call("research_status", {"db": db})
    assert not err and status["counts"]["claim"] == 1


def test_unverified_evidence_cannot_support_an_e1_claim(tmp_path):
    db = str(tmp_path / "research.db")
    call("research_init", {"question": "Q", "db": db})
    source, _ = call("add_source", {"title": "S", "db": db})
    evidence, _ = call(
        "add_evidence",
        {
            "source_id": source["id"],
            "locator": "p. 1",
            "excerpt": "text",
            "summary": "summary",
            "relevance": 0.5,
            "support": 0.5,
            "existence": True,
            "db": db,  # locator_verified / entailment / scope_match left false
        },
    )
    assert not evidence["fully_verified"]

    payload, err = call(
        "register_claim",
        {
            "statement": "claim",
            "level": "E1",
            "confidence": 0.5,
            "evidence_ids": [evidence["id"]],
            "db": db,
        },
    )
    assert err, "the evidence ladder must fail closed rather than accept unverified evidence"
    assert "verification" in payload["error"]


def test_causal_claim_below_e4_is_refused(tmp_path):
    """Fully verified literature evidence still cannot carry a causal claim."""
    db = str(tmp_path / "research.db")
    call("research_init", {"question": "Q", "db": db})
    source, _ = call("add_source", {"title": "S", "db": db})
    evidence, _ = call(
        "add_evidence",
        {
            "source_id": source["id"],
            "locator": "p. 1",
            "excerpt": "text",
            "summary": "summary",
            "relevance": 0.9,
            "support": 0.9,
            "existence": True,
            "locator_verified": True,
            "entailment": True,
            "scope_match": True,
            "db": db,
        },
    )
    payload, err = call(
        "register_claim",
        {
            "statement": "X causes Y",
            "level": "E1",
            "confidence": 0.9,
            "claim_type": "causal",
            "evidence_ids": [evidence["id"]],
            "db": db,
        },
    )
    assert err and "causal" in payload["error"].lower()


def test_contract_failures_are_tool_errors_not_transport_errors(tmp_path):
    db = str(tmp_path / "research.db")
    call("research_init", {"question": "Q", "db": db})
    response = handle(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "research_impact",
                "arguments": {"node_id": "does_not_exist", "db": db},
            },
        }
    )
    assert "error" not in response, (
        "an agent-visible tool error must not look like a broken connection"
    )
    assert response["result"]["isError"]


def test_prefilter_reports_that_it_cannot_certify_entailment(tmp_path):
    payload, err = call(
        "evidence_prefilter", {"claim": "anything", "corpus": str(tmp_path / "empty.corpus.db")}
    )
    assert not err
    assert "cannot certify" in payload["warning"]
