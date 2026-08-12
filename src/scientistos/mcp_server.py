"""Model Context Protocol server exposing the research graph as typed tools.

The CLI can search literature and audit the graph, but it cannot record evidence or
claims. That gap forces agents to hand-write Python, which loses the schema validation
the engine relies on. This server closes it: every write goes through ResearchEngine, so
the evidence-ladder contracts in `_validate_claim_evidence` still fail closed, and the
failure comes back to the agent as a structured tool error rather than a stack trace.

Speaks JSON-RPC 2.0 over stdio with no third-party dependency, matching the project's
practice of keeping the core install light.

Run with `science-mcp`, or `python -m scientistos.mcp_server`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .engine import ResearchEngine
from .models import (
    ClaimType,
    EvidenceLevel,
    EvidenceVerification,
    NodeType,
    SourceRecord,
)
from .modules.corpus import LocalCorpus
from .modules.evidence import ConservativeLexicalVerifier, EvidencePassage
from .modules.integrity import audit_research_graph
from .store import GraphStore

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "scientistos", "version": "0.6.0"}

DB = {"type": "string", "description": "Path to the research graph", "default": "research.db"}
CORPUS = {
    "type": "string",
    "description": "Path to the local corpus",
    "default": "research.corpus.db",
}


def _engine(args: dict[str, Any]) -> ResearchEngine:
    return ResearchEngine(Path(str(args.get("db") or "research.db")))


def _store(args: dict[str, Any]) -> GraphStore:
    return GraphStore(Path(str(args.get("db") or "research.db")))


def _corpus(args: dict[str, Any]) -> LocalCorpus:
    return LocalCorpus(Path(str(args.get("corpus") or "research.corpus.db")))


# --- Tool implementations ---------------------------------------------------------------------


def tool_status(args: dict[str, Any]) -> dict[str, Any]:
    store = _store(args)
    counts: dict[str, int] = {}
    for row in store.list_nodes():
        counts[row["node_type"]] = counts.get(row["node_type"], 0) + 1
    return {"counts": counts, "graph_digest": store.graph_digest()}


def tool_init(args: dict[str, Any]) -> dict[str, Any]:
    rq = _engine(args).start(str(args["question"]), scope=args.get("scope"))
    return {"id": rq.id, "question": rq.question, "scope": rq.scope}


def tool_add_source(args: dict[str, Any]) -> dict[str, Any]:
    source = _engine(args).add_source(
        SourceRecord(
            title=str(args["title"]),
            doi=args.get("doi"),
            url=args.get("url"),
            year=args.get("year"),
            authors=list(args.get("authors") or []),
            venue=args.get("venue"),
            retraction_status=str(args.get("retraction_status") or "unknown"),
        )
    )
    return {"id": source.id, "title": source.title}


def tool_add_evidence(args: dict[str, Any]) -> dict[str, Any]:
    verification = EvidenceVerification(
        existence=bool(args.get("existence", False)),
        locator=bool(args.get("locator_verified", False)),
        entailment=bool(args.get("entailment", False)),
        scope_match=bool(args.get("scope_match", False)),
        checked_by=str(args.get("checked_by") or "unverified"),
    )
    evidence = _engine(args).add_evidence(
        str(args["source_id"]),
        str(args["locator"]),
        str(args["excerpt"]),
        str(args["summary"]),
        float(args["relevance"]),
        float(args["support"]),
        verification=verification,
    )
    return {
        "id": evidence.id,
        "fully_verified": verification.minimum_pass,
        "note": (
            "Verification flags are incomplete, so this evidence cannot support an E1+ claim."
            if not verification.minimum_pass
            else "Evidence passes the minimum verification bar for E1+ claims."
        ),
    }


def tool_register_hypothesis(args: dict[str, Any]) -> dict[str, Any]:
    hypothesis = _engine(args).register_hypothesis(
        str(args["question_id"]),
        str(args["statement"]),
        [str(x) for x in (args.get("predictions") or [])],
        str(args.get("rationale") or ""),
    )
    return {"id": hypothesis.id, "statement": hypothesis.statement}


def tool_add_assumption(args: dict[str, Any]) -> dict[str, Any]:
    assumption = _engine(args).add_assumption(str(args["target_id"]), str(args["statement"]))
    return {"id": assumption.id, "statement": assumption.statement}


def tool_register_claim(args: dict[str, Any]) -> dict[str, Any]:
    claim = _engine(args).register_claim(
        str(args["statement"]),
        level=EvidenceLevel(str(args["level"])),
        confidence=float(args["confidence"]),
        claim_type=ClaimType(str(args.get("claim_type") or "descriptive")),
        evidence_ids=[str(x) for x in (args.get("evidence_ids") or [])],
        result_ids=[str(x) for x in (args.get("result_ids") or [])],
        assumption_ids=[str(x) for x in (args.get("assumption_ids") or [])],
        qualifiers=[str(x) for x in (args.get("qualifiers") or [])],
    )
    return {"id": claim.id, "level": claim.level.value, "statement": claim.statement}


def tool_impact(args: dict[str, Any]) -> dict[str, Any]:
    rows = _engine(args).impact(str(args["node_id"]), max_depth=int(args.get("max_depth") or 8))
    return {"affected": rows}


def tool_integrity(args: dict[str, Any]) -> dict[str, Any]:
    report = audit_research_graph(_store(args))
    return {
        "passed": report.passed,
        "graph_digest": report.graph_digest,
        "findings": [
            {
                "severity": f.severity.value,
                "category": f.category,
                "node_id": f.node_id,
                "message": f.message,
            }
            for f in report.findings
        ],
    }


def tool_verify_store(args: dict[str, Any]) -> dict[str, Any]:
    ok, error = _store(args).verify_event_chain()
    return {"passed": ok, "error": error}


def tool_list_nodes(args: dict[str, Any]) -> dict[str, Any]:
    node_type = args.get("node_type")
    rows = _store(args).list_nodes(NodeType(str(node_type)) if node_type else None)
    limit = int(args.get("limit") or 50)
    return {"total": len(rows), "returned": min(limit, len(rows)), "nodes": rows[:limit]}


def tool_corpus_search(args: dict[str, Any]) -> dict[str, Any]:
    hits = _corpus(args).search(str(args["query"]), limit=int(args.get("limit") or 8))
    return {
        "hits": [
            {
                "score": round(h.score, 4),
                "source_id": h.chunk.source_id,
                "locator": h.chunk.locator,
                "text": h.chunk.text,
            }
            for h in hits
        ]
    }


def tool_evidence_prefilter(args: dict[str, Any]) -> dict[str, Any]:
    verifier = ConservativeLexicalVerifier()
    claim = str(args["claim"])
    rows = []
    for hit in _corpus(args).search(claim, limit=int(args.get("limit") or 8)):
        passage = EvidencePassage(hit.chunk.source_id, hit.chunk.locator, hit.chunk.text)
        decision = verifier.verify(claim, passage)
        rows.append(
            {
                "source_id": passage.source_id,
                "locator": passage.locator,
                "relevance": round(decision.relevance, 3),
                "entailment_cap": round(decision.entailment, 3),
                "numerical_agreement": decision.numerical_agreement,
                "decision": decision.label.value,
            }
        )
    return {
        "candidates": rows,
        "warning": (
            "This lexical pre-filter shortlists passages only. It cannot certify semantic "
            "entailment, so it can never justify promoting a claim on its own."
        ),
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "research_status",
        "description": "Node counts and the current graph digest. Cheap orientation call, run it first.",
        "inputSchema": {"type": "object", "properties": {"db": DB}},
        "handler": tool_status,
    },
    {
        "name": "research_init",
        "description": "Open a research question and create the graph if it does not exist.",
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string"}, "scope": {"type": "string"}, "db": DB},
            "required": ["question"],
        },
        "handler": tool_init,
    },
    {
        "name": "add_source",
        "description": "Record a source. Never invent a title, DOI or year; use only real metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "doi": {"type": "string"},
                "url": {"type": "string"},
                "year": {"type": "integer"},
                "authors": {"type": "array", "items": {"type": "string"}},
                "venue": {"type": "string"},
                "retraction_status": {
                    "type": "string",
                    "enum": ["unknown", "active", "retracted"],
                    "default": "unknown",
                },
                "db": DB,
            },
            "required": ["title"],
        },
        "handler": tool_add_source,
    },
    {
        "name": "add_evidence",
        "description": (
            "Attach a verified passage from a source. The four verification flags assert that you "
            "personally read the passage at that locator. All four must be true before the evidence "
            "can support an E1+ claim. Use a negative support value for contradicting evidence, and "
            "never discard it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_id": {"type": "string"},
                "locator": {
                    "type": "string",
                    "description": "Exact position, e.g. 'section 4.2, p. 11'",
                },
                "excerpt": {"type": "string", "description": "Verbatim text you actually read"},
                "summary": {"type": "string"},
                "relevance": {"type": "number", "minimum": 0, "maximum": 1},
                "support": {"type": "number", "minimum": -1, "maximum": 1},
                "existence": {"type": "boolean", "description": "The source really exists"},
                "locator_verified": {
                    "type": "boolean",
                    "description": "The passage is at that locator",
                },
                "entailment": {
                    "type": "boolean",
                    "description": "The passage really entails the summary",
                },
                "scope_match": {
                    "type": "boolean",
                    "description": "The scope matches the intended use",
                },
                "checked_by": {"type": "string"},
                "db": DB,
            },
            "required": ["source_id", "locator", "excerpt", "summary", "relevance", "support"],
        },
        "handler": tool_add_evidence,
    },
    {
        "name": "register_hypothesis",
        "description": "Register a testable hypothesis with its discriminating predictions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question_id": {"type": "string"},
                "statement": {"type": "string"},
                "predictions": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string"},
                "db": DB,
            },
            "required": ["question_id", "statement"],
        },
        "handler": tool_register_hypothesis,
    },
    {
        "name": "add_assumption",
        "description": "Mark an explicit assumption a hypothesis or claim depends on.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_id": {"type": "string"},
                "statement": {"type": "string"},
                "db": DB,
            },
            "required": ["target_id", "statement"],
        },
        "handler": tool_add_assumption,
    },
    {
        "name": "register_claim",
        "description": (
            "Register a claim at the evidence level its lineage actually supports. The engine "
            "fails closed: E1+ needs fully verified evidence, E2+ needs results, E3+ needs an "
            "uncertainty record, E4+ needs an independent reproduction of every result, E5 needs "
            "two distinct experiments, and a causal claim needs E4 or higher. If this returns an "
            "error, get the missing evidence rather than lowering the level you ask for."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "statement": {"type": "string"},
                "level": {"type": "string", "enum": ["E0", "E1", "E2", "E3", "E4", "E5"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "claim_type": {
                    "type": "string",
                    "enum": [c.value for c in ClaimType],
                    "default": "descriptive",
                },
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                "result_ids": {"type": "array", "items": {"type": "string"}},
                "assumption_ids": {"type": "array", "items": {"type": "string"}},
                "qualifiers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Scope limits. Required in practice when opposing evidence exists.",
                },
                "db": DB,
            },
            "required": ["statement", "level", "confidence"],
        },
        "handler": tool_register_claim,
    },
    {
        "name": "research_impact",
        "description": "Trace what else depends on a node. Run before changing or demoting anything.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "max_depth": {"type": "integer", "minimum": 1, "maximum": 32, "default": 8},
                "db": DB,
            },
            "required": ["node_id"],
        },
        "handler": tool_impact,
    },
    {
        "name": "research_integrity",
        "description": (
            "Audit the whole graph. Repair any blocking finding by correcting the graph, never by "
            "weakening the check."
        ),
        "inputSchema": {"type": "object", "properties": {"db": DB}},
        "handler": tool_integrity,
    },
    {
        "name": "research_verify_store",
        "description": "Verify the hash-chained provenance log has not been tampered with.",
        "inputSchema": {"type": "object", "properties": {"db": DB}},
        "handler": tool_verify_store,
    },
    {
        "name": "research_list_nodes",
        "description": "List graph nodes, optionally filtered by type. Use it to read real node ids.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_type": {"type": "string", "enum": [t.value for t in NodeType]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
                "db": DB,
            },
        },
        "handler": tool_list_nodes,
    },
    {
        "name": "corpus_search",
        "description": "Full-text search over the local scientific corpus. Returns passages with locators.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8},
                "corpus": CORPUS,
            },
            "required": ["query"],
        },
        "handler": tool_corpus_search,
    },
    {
        "name": "evidence_prefilter",
        "description": (
            "Deterministic lexical shortlist of passages for a claim. It narrows what you must read. "
            "It cannot certify entailment and cannot promote a claim."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8},
                "corpus": CORPUS,
            },
            "required": ["claim"],
        },
        "handler": tool_evidence_prefilter,
    },
]

HANDLERS = {tool["name"]: tool["handler"] for tool in TOOLS}
TOOL_SCHEMAS = [{k: v for k, v in tool.items() if k != "handler"} for tool in TOOLS]


# --- JSON-RPC plumbing ------------------------------------------------------------------------


def _result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _text(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2, default=str)}],
        "isError": is_error,
    }


def handle(message: dict[str, Any]) -> dict[str, Any] | None:
    """Return a JSON-RPC response, or None for notifications."""
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") or {}

    if method == "initialize":
        requested = params.get("protocolVersion")
        return _result(
            request_id,
            {
                "protocolVersion": requested if isinstance(requested, str) else PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        )

    if method in {"notifications/initialized", "notifications/cancelled"}:
        return None

    if method == "ping":
        return _result(request_id, {})

    if method == "tools/list":
        return _result(request_id, {"tools": TOOL_SCHEMAS})

    if method == "tools/call":
        name = params.get("name")
        handler = HANDLERS.get(str(name))
        if handler is None:
            return _error(request_id, -32602, f"unknown tool: {name}")
        arguments = params.get("arguments") or {}
        try:
            return _result(request_id, _text(handler(arguments)))
        except (ValueError, KeyError, LookupError, TypeError, OSError) as exc:
            # Contract violations are the normal way this server says no. Report them as tool
            # errors so the agent can react, rather than as transport failures.
            return _result(
                request_id,
                _text({"error": f"{type(exc).__name__}: {exc}"}, is_error=True),
            )

    if request_id is None:
        return None
    return _error(request_id, -32601, f"method not found: {method}")


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            sys.stdout.write(json.dumps(_error(None, -32700, "parse error")) + "\n")
            sys.stdout.flush()
            continue
        response = handle(message)
        if response is not None:
            sys.stdout.write(json.dumps(response, default=str) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
