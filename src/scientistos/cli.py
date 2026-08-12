from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .engine import ResearchEngine
from .evals.benchmark_war import load_benchmark_manifest, paired_records_from_manifests
from .evals.capabilities import TARGETS
from .evals.engineering_v06 import engineering_status
from .evals.external import ADAPTERS
from .evals.parity import load_external_record
from .evals.registry import BENCHMARKS
from .evals.victory import ENGINEERING_READY, mission_complete, mission_status
from .models import NodeType, RunManifest
from .modules.corpus import LocalCorpus
from .modules.evidence import ConservativeLexicalVerifier, EvidencePassage
from .modules.falsification import default_falsification_plan
from .modules.integrity import audit_research_graph
from .modules.literature import CrossrefBackend, OpenAlexBackend, SemanticScholarBackend
from .modules.methods_registry import METHODS
from .modules.replay import build_replay_package, verify_replay_package
from .modules.search_strategy import default_search_plan, execute_search_plan
from .store import GraphStore
from .workflows import EvidenceFirstWorkflow

app = typer.Typer(no_args_is_help=True, help="ScientistOS evidence-first research CLI")
console = Console()


@app.command()
def init(
    question: str, db: Path = typer.Option(Path("research.db"), help="SQLite research graph")
) -> None:
    engine = ResearchEngine(db)
    rq = engine.start(question)
    console.print(f"Created [bold]{rq.id}[/bold]: {rq.question}")


@app.command()
def status(db: Path = typer.Option(Path("research.db"))) -> None:
    store = GraphStore(db)
    rows = store.list_nodes()
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["node_type"]] = counts.get(row["node_type"], 0) + 1
    table = Table("Node type", "Count")
    for node_type in NodeType:
        if counts.get(node_type.value):
            table.add_row(node_type.value, str(counts[node_type.value]))
    console.print(table)
    console.print(f"Graph digest: [dim]{store.graph_digest()}[/dim]")


@app.command("verify-store")
def verify_store(db: Path = typer.Option(Path("research.db"))) -> None:
    ok, error = GraphStore(db).verify_event_chain()
    if not ok:
        console.print(f"[red]FAIL[/red] {error}")
        raise typer.Exit(1)
    console.print("[green]PASS[/green] event chain is internally consistent")


@app.command("dump")
def dump(db: Path = typer.Option(Path("research.db"))) -> None:
    console.print_json(json.dumps(GraphStore(db).list_nodes(), default=str))


@app.command("export-graph")
def export_graph(
    output: Path = typer.Argument(..., help="Output JSON snapshot"),
    db: Path = typer.Option(Path("research.db")),
) -> None:
    path = GraphStore(db).export_snapshot(output)
    console.print(f"Exported graph snapshot to [bold]{path}[/bold]")


@app.command("impact")
def impact(
    node_id: str,
    db: Path = typer.Option(Path("research.db")),
    max_depth: int = typer.Option(8, min=1, max=32),
) -> None:
    rows = ResearchEngine(db).impact(node_id, max_depth=max_depth)
    table = Table("Depth", "Affected node", "Dependency")
    for row in rows:
        table.add_row(str(row["depth"]), str(row["id"]), str(row["via"]))
    console.print(table)


@app.command("integrity")
def integrity(db: Path = typer.Option(Path("research.db"))) -> None:
    report = audit_research_graph(GraphStore(db))
    table = Table("Severity", "Category", "Node", "Finding")
    for finding in report.findings:
        table.add_row(finding.severity.value, finding.category, finding.node_id, finding.message)
    console.print(table)
    console.print(f"Graph digest: [dim]{report.graph_digest}[/dim]")
    if not report.passed:
        console.print(f"[red]FAIL[/red] {len(report.blocking)} blocking finding(s)")
        raise typer.Exit(1)
    console.print("[green]PASS[/green] research graph integrity checks")


@app.command("falsification-plan")
def falsification_plan() -> None:
    table = Table("Category", "Attack", "Discriminating test")
    for probe in default_falsification_plan():
        table.add_row(probe.category, probe.question, probe.discriminating_test)
    console.print(table)


@app.command("query-plan")
def query_plan(
    question: str, facet: list[str] = typer.Option(None, "--facet", help="Additional search facet")
) -> None:
    plan = default_search_plan(question, facets=facet or [])
    table = Table("Depth", "Purpose", "Query")
    for q in plan.queries:
        table.add_row(str(q.depth), q.purpose, q.query)
    console.print(table)


@app.command("lit-search")
def lit_search(
    query: str,
    limit: int = typer.Option(10, min=1, max=100),
    provider: str = typer.Option("semantic-scholar", help="semantic-scholar|openalex|crossref|all"),
) -> None:
    """Search scholarly indexes. Discovery is not claim verification."""

    async def run() -> None:
        backends = _backends(provider)
        plan = default_search_plan(query)
        report = await execute_search_plan(plan, backends, per_query_limit=limit, total_limit=limit)
        table = Table("Year", "Title", "DOI", "Cites", "Provider")
        for work in report.works:
            table.add_row(
                str(work.year or ""),
                work.title,
                work.doi or "",
                str(work.citation_count if work.citation_count is not None else ""),
                work.provider,
            )
        console.print(table)
        console.print(
            f"Coverage proxy={report.search_coverage:.2f}; duplicates removed={report.duplicates_removed}; "
            f"providers={', '.join(report.provider_names)}"
        )
        for warning in report.warnings:
            console.print(f"[yellow]WARNING[/yellow] {warning}")

    asyncio.run(run())


@app.command("lit-ingest")
def lit_ingest(
    query: str,
    db: Path = typer.Option(Path("research.db")),
    corpus: Path | None = typer.Option(None),
    limit: int = typer.Option(25, min=1, max=200),
    provider: str = typer.Option("all"),
) -> None:
    """Search and persist source metadata into the immutable research graph."""

    async def run() -> None:
        wf = EvidenceFirstWorkflow(db, corpus)
        plan = default_search_plan(query)
        report, ingested = await wf.search_and_ingest(
            plan, _backends(provider), per_query_limit=min(limit, 100), total_limit=limit
        )
        created = sum(1 for x in ingested if x.newly_created)
        console.print(
            f"Ingested {created} new sources ({len(ingested) - created} already present); "
            f"coverage proxy={report.search_coverage:.2f}"
        )

    asyncio.run(run())


@app.command("corpus-add")
def corpus_add(
    source_id: str,
    path: Path,
    corpus: Path = typer.Option(Path("research.corpus.db")),
    db: Path = typer.Option(Path("research.db")),
) -> None:
    count = EvidenceFirstWorkflow(db, corpus).index_source_file(source_id, path)
    console.print(f"Indexed {count} chunks from {path}")


@app.command("corpus-search")
def corpus_search(
    query: str,
    corpus: Path = typer.Option(Path("research.corpus.db")),
    limit: int = typer.Option(8, min=1, max=50),
) -> None:
    table = Table("Score", "Source", "Locator", "Excerpt")
    for hit in LocalCorpus(corpus).search(query, limit=limit):
        excerpt = " ".join(hit.chunk.text.split())[:180]
        table.add_row(f"{hit.score:.3f}", hit.chunk.source_id, hit.chunk.locator, excerpt)
    console.print(table)


@app.command("evidence-prefilter")
def evidence_prefilter(
    claim: str,
    corpus: Path = typer.Option(Path("research.corpus.db")),
    limit: int = typer.Option(8, min=1, max=50),
) -> None:
    """Run the reproducible lexical pre-filter. It intentionally cannot certify entailment."""
    verifier = ConservativeLexicalVerifier()
    table = Table("Source", "Locator", "Relevance", "Entailment cap", "Numeric", "Decision")
    for hit in LocalCorpus(corpus).search(claim, limit=limit):
        passage = EvidencePassage(hit.chunk.source_id, hit.chunk.locator, hit.chunk.text)
        d = verifier.verify(claim, passage)
        table.add_row(
            passage.source_id,
            passage.locator,
            f"{d.relevance:.2f}",
            f"{d.entailment:.2f}",
            str(d.numerical_agreement),
            d.label.value,
        )
    console.print(table)
    console.print(
        "[dim]This pre-filter cannot promote a claim to verified support; use an independent semantic verifier.[/dim]"
    )


@app.command("replay-package")
def replay_package(
    run_id: str,
    output: Path,
    include: list[str] = typer.Option(
        ..., "--include", help="Relative file to include; repeat for multiple files"
    ),
    workspace: Path = typer.Option(Path(".")),
    db: Path = typer.Option(Path("research.db")),
) -> None:
    """Create an allowlisted, content-addressed replay package for a recorded run."""
    node_type, payload = GraphStore(db).get_node(run_id)
    if node_type != NodeType.RUN_MANIFEST:
        raise typer.BadParameter(f"{run_id} is not a run manifest")
    manifest = build_replay_package(
        RunManifest.model_validate(payload),
        workspace=workspace,
        include_paths=include,
        output_zip=output,
    )
    console.print(f"Created replay package [bold]{output}[/bold] digest={manifest.digest}")


@app.command("verify-replay")
def verify_replay(path: Path) -> None:
    ok, issues = verify_replay_package(path)
    if not ok:
        for issue in issues:
            console.print(f"[red]FAIL[/red] {issue}")
        raise typer.Exit(1)
    console.print("[green]PASS[/green] replay package digests verified")


@app.command("capabilities")
def capabilities() -> None:
    table = Table("Capability", "Baselines to beat", "Benchmarks", "Release gate")
    for target in TARGETS:
        table.add_row(
            target.capability,
            ", ".join(target.baselines),
            ", ".join(target.benchmarks),
            target.release_gate,
        )
    console.print(table)


@app.command("methods")
def methods() -> None:
    table = Table("Method", "Family", "Purpose", "Required diagnostics")
    for name, spec in sorted(METHODS.items()):
        table.add_row(name, spec.family.value, spec.purpose, ", ".join(spec.minimum_diagnostics))
    console.print(table)


@app.command("benchmarks")
def benchmarks() -> None:
    table = Table("Benchmark", "Purpose", "Upstream")
    for name, spec in sorted(BENCHMARKS.items()):
        table.add_row(name, spec["purpose"], spec["upstream"])
    console.print(table)


@app.command("benchmark-adapters")
def benchmark_adapters() -> None:
    table = Table("Benchmark", "Capability", "Expected score artifact")
    for name, adapter in sorted(ADAPTERS.items()):
        table.add_row(name, adapter.capability, adapter.score_file)
    console.print(table)


@app.command("benchmark-record")
def benchmark_record(record: Path) -> None:
    r = load_external_record(record)
    console.print_json(
        json.dumps(
            {
                "capability": r.capability,
                "benchmark": r.benchmark,
                "model": r.model,
                "scaffold": r.scaffold,
                "scores": r.scores,
                "matched_budget": r.matched_budget,
                "raw_artifacts_retained": r.raw_artifacts_retained,
                "blind_adjudication": r.blind_adjudication,
                "comparison_fingerprint": r.comparison_fingerprint,
            }
        )
    )


@app.command("benchmark-pair")
def benchmark_pair(
    scientistos_manifest: Path,
    baseline_manifest: Path,
    output_dir: Path = typer.Option(Path("benchmark-records")),
    blind_adjudication: bool = typer.Option(
        False, help="Set only when subjective outputs were evaluated blind"
    ),
) -> None:
    """Convert two strictly matched benchmark manifests into immutable victory-ledger records."""
    a = load_benchmark_manifest(scientistos_manifest)
    b = load_benchmark_manifest(baseline_manifest)
    ta, cb = paired_records_from_manifests(a, b, blind_adjudication=blind_adjudication)
    output_dir.mkdir(parents=True, exist_ok=True)
    for record in (ta, cb):
        path = output_dir / f"{record.benchmark}-{record.scaffold}-seed{a.seed}.json"
        path.write_text(
            json.dumps(
                {
                    "capability": record.capability,
                    "benchmark": record.benchmark,
                    "model": record.model,
                    "scaffold": record.scaffold,
                    "scores": list(record.scores),
                    "matched_budget": record.matched_budget,
                    "raw_artifacts_retained": record.raw_artifacts_retained,
                    "blind_adjudication": record.blind_adjudication,
                    "comparison_fingerprint": record.comparison_fingerprint,
                },
                sort_keys=True,
                indent=2,
            ),
            encoding="utf-8",
        )
        console.print(f"Wrote [bold]{path}[/bold]")


@app.command("engineering-status")
def engineering_status_command(
    strict: bool = typer.Option(
        False, help="Exit non-zero if any known specialist engineering gate is incomplete"
    ),
) -> None:
    """Show the nine specialist engineering gates separately from external victory evidence."""
    cells = engineering_status()
    table = Table("Capability", "Engineering state", "Known blockers")
    for cell in cells:
        table.add_row(
            cell.capability,
            "READY" if cell.ready else "BLOCKED",
            "; ".join(cell.blockers) or "none",
        )
    console.print(table)
    ready = all(c.ready for c in cells)
    console.print(
        "[green]NO KNOWN ENGINEERING BLOCKERS[/green]"
        if ready
        else "[red]ENGINEERING BLOCKERS REMAIN[/red]"
    )
    if strict and not ready:
        raise typer.Exit(3)


@app.command("victory-status")
def victory_status(
    record: list[Path] = typer.Option(
        [], "--record", help="External benchmark record JSON; repeat for multiple records"
    ),
    records_dir: Path | None = typer.Option(
        None, help="Directory containing external benchmark record JSON files"
    ),
    strict: bool = typer.Option(
        False, help="Exit non-zero until the full nine-capability mission is complete"
    ),
) -> None:
    """Show the exact nine-cell mission ledger. No external evidence means no green claim."""
    paths = list(record)
    if records_dir is not None:
        if not records_dir.exists():
            raise typer.BadParameter(f"records directory does not exist: {records_dir}")
        paths.extend(sorted(records_dir.glob("*.json")))
    rows = []
    for path in paths:
        rows.append(load_external_record(path))
    cells = mission_status(engineering=ENGINEERING_READY, records=rows)
    table = Table("Capability", "Target baseline", "State", "Evidence", "Blockers")
    for cell in cells:
        evidence = (
            ", ".join(
                f"{x.benchmark}: Δ={x.mean_delta:.4g}, CI95=[{x.ci95[0]:.4g},{x.ci95[1]:.4g}]"
                for x in cell.comparisons
            )
            or "none"
        )
        table.add_row(
            cell.criterion.capability,
            cell.criterion.baseline,
            cell.state.value,
            evidence,
            "; ".join(cell.blockers),
        )
    console.print(table)
    complete = mission_complete(cells)
    console.print(
        "[green]MISSION COMPLETE[/green]"
        if complete
        else "[yellow]MISSION INCOMPLETE[/yellow] external superiority/parity evidence is still missing for one or more rows"
    )
    if strict and not complete:
        raise typer.Exit(2)


def _backends(provider: str):
    normalized = provider.strip().lower()
    mapping = {
        "semantic-scholar": SemanticScholarBackend,
        "semanticscholar": SemanticScholarBackend,
        "s2": SemanticScholarBackend,
        "openalex": OpenAlexBackend,
        "crossref": CrossrefBackend,
    }
    if normalized == "all":
        return [SemanticScholarBackend(), OpenAlexBackend(), CrossrefBackend()]
    if normalized not in mapping:
        raise typer.BadParameter("provider must be semantic-scholar, openalex, crossref, or all")
    return [mapping[normalized]()]


if __name__ == "__main__":
    app()
