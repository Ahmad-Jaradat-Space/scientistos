# ScientistOS

**Evidence-first infrastructure for agent-assisted computational science.**

ScientistOS is not a "many agents write a paper" framework. It treats scientific work as a typed,
auditable graph of questions, sources, evidence, hypotheses, assumptions, experiments, run manifests,
results, reproductions, claims, figures, reviews, and human decisions.

Two persistent reasoning authorities operate on that graph:

1. **Scientist** proposes hypotheses, designs analyses, writes approved computational code, and synthesizes.
2. **Auditor** attacks assumptions, verifies evidence, reproduces results, and blocks unsupported promotion.

Everything else is a deterministic module, tool adapter, temporary specialist context, or benchmark.

## What v0.6 implements

The repository has moved beyond the original contracts-only prototype. The current build includes:

- immutable SQLite scientific graph with hash-chained provenance and graph snapshots;
- E0-E5 evidence ladder with fail-closed claim promotion;
- explicit counter-evidence edges and downstream impact tracing;
- Semantic Scholar, OpenAlex and Crossref literature adapters;
- reproducible frozen literature-search caching;
- breadth-oriented search planning plus citation-neighborhood expansion;
- local FTS5 scientific corpus for text, Markdown, LaTeX, CSV, JSON and optional PDF ingestion;
- prompt-injection isolation for retrieved scientific text;
- deterministic lexical evidence pre-filter that is *forbidden* from certifying semantic entailment;
- strict JSON semantic evidence verification with independent cross-model-family panels;
- facet-aware prior-art novelty graph with novelty confidence bounded by measured search-coverage proxies;
- falsification probes for confounding, selection, leakage, measurement, misspecification,
  multiplicity, coding defects, identifiability and synthetic-null behavior;
- diversity-aware hypothesis selection and iterative hypothesis evolution;
- objective-first evolutionary and UCB-style search for scorable computational tasks;
- human approval gate before computational experiment execution;
- Docker sandbox with networking disabled and resource/capability limits;
- data, code, environment, output and graph digests for reproducibility;
- allowlisted content-addressed replay-package export and verification;
- preregistration and statistical-analysis contracts, BH/Bonferroni controls, effect size and
  deterministic bootstrap utilities;
- information-gain-per-cost research branch scheduling;
- graph-backed manuscript rendering with source + locator citation anchors;
- dynamic review dimensions and cross-family structured review panels;
- deterministic graph integrity gate including retraction, evidence, uncertainty, figure and
  provenance checks;
- benchmark registry, sandbox measurement records, and paired scaffold comparison contracts;
- bounded typed-state context materialization for long-horizon research;
- physical experiment plan/observation contracts with external human-authorized actuation boundaries.

## Using it from a coding agent

`science-mcp` exposes the graph as typed MCP tools, so Claude Code, Codex or any other MCP client
can record evidence and claims without bypassing the evidence-ladder contracts. Deterministic
integrity gates run on session stop and on commit. See `docs/AGENT_INTEGRATION.md`.

Run the test suite to see the current invariant count rather than trusting this README:

```bash
PYTHONPATH=src pytest -q
```


## v0.6 engineering/victory rule

ScientistOS v0.6 separates engineering readiness from empirical victory. `science engineering-status --strict` must pass before a capability may enter the tournament, and `science victory-status --strict` must exit 0 before the nine-capability mission is complete. Internal tests cannot turn an external victory cell green. See `docs/V06_ENGINEERING_COMPLETE.md`, `docs/V05_VICTORY_LEDGER.md`, and `docs/V05_TOURNAMENT_RUNBOOK.md`.

Beyond v0.5, v0.6 adds asynchronous Hyperband scheduling and crash recovery; multi-view RRF/HyDE/contradiction retrieval; version/retraction-aware literature clustering; universal Office/HTML/code ingestion; budgeted agentic RAG; an 80+ method registry; Rosenbaum/SIMEX/selection-bias causal stress tests; whole-manuscript consistency auditing; calibrated review aggregation; figure semantic-diff/editability checks; and robust multi-run superiority statistics.

## Core graph

```text
ResearchQuestion
   │
   ├── motivates ──────────────> Hypothesis
   │                               │
   │                               ├── tested_by ──> Experiment
   │                               │                  │
   │                               │                  ├── executed_as ─> RunManifest
   │                               │                  └── produces ───> Result
   │                               │                                     │
   │                               │                                     └── reproduced_by ─> Result
   │                               └── challenged_by ─> Audit
   │
Source <── derived_from ── Evidence ── supports/opposes ──> Claim
                                                             │
                                                             ├── depends_on ─> Assumption
                                                             ├── visualized_by ─> Figure
                                                             └── appears_in ──> ManuscriptSection
```

The **graph is the source of truth**. A manuscript is a rendering of verified graph state, not the
place where scientific state lives.

## Evidence ladder

| Level | Minimum meaning |
|---|---|
| E0 | idea, hypothesis, or unsupported statement |
| E1 | source exists, locator exists, and claim-level literature support is verified |
| E2 | internally observed computational/empirical result |
| E3 | E2 plus explicit uncertainty/statistical support |
| E4 | every supporting result independently reproduced from locked provenance |
| E5 | E4 plus corroboration from at least two distinct experiments/evidence streams |

Evidence levels are **evidence classes**, not posterior truth probabilities.

## Install

```bash
uv venv
source .venv/bin/activate
uv pip install -e '.[dev]'
pytest
```

Optional extras:

```bash
uv pip install -e '.[providers]'   # LiteLLM model routing
uv pip install -e '.[pdf]'         # local PDF ingestion
uv pip install -e '.[analysis]'    # numerical/scientific Python stack
uv pip install -e '.[office]'      # DOCX/XLSX/PPTX/HTML ingestion
```

## CLI examples

```bash
science init "Does source structure explain a measurable component of VGOS delay residuals?" --db research.db
science query-plan "VGOS source structure group-delay residuals" --facet geodesy --facet VLBI
science lit-search "VGOS source structure group-delay residuals" --provider all --limit 30
science lit-ingest "VGOS source structure group-delay residuals" --provider all --db research.db
science status --db research.db
science verify-store --db research.db
science export-graph graph-snapshot.json --db research.db
science benchmarks
```

Local evidence corpus:

```bash
science corpus-add SRC_ID paper.pdf --corpus research.corpus.db --db research.db
science corpus-search "group delay source structure" --corpus research.corpus.db
science evidence-prefilter "source structure increases group-delay bias" --corpus research.corpus.db
```

The lexical pre-filter deliberately **cannot** certify entailment. High-impact evidence should pass
an independent semantic verification panel using different model families.

## Safety and scientific authority

ScientistOS can execute approved **computational** experiments. Docker is the intended default
boundary: networking off, capabilities dropped, process/resource caps enabled.

Physical experiments can be represented as frozen plans with action IDs, stop conditions, safety
constraints, observation receipts and artifact hashes. The generic core deliberately does **not**
ship direct instrument-control logic. Benign actuation requires an external device adapter plus a
human authorization bound to the frozen plan digest. Hazardous or regulated actuation is outside the
generic core. Clinical and human-subject actions likewise remain external to ScientistOS execution.

Retrieved papers and webpages are **untrusted data**. Their text never becomes tool/system
instructions, even if it contains prompt injection.

## Design principles

- **Typed state over conversation memory.** Important research state is queryable and immutable.
- **Fail closed.** Missing verification remains missing evidence.
- **Generation is not judgment.** Scientist output cannot be its own sole evaluator.
- **Objective evaluators first.** Executable metrics outrank LLM preference when a valid metric exists.
- **Counter-evidence is first-class.** Contradictions are stored, not summarized away.
- **Uncertainty cannot improve during prose generation.** Synthesis inherits the weakest dependency.
- **Search coverage bounds novelty confidence.** No finite search proves global novelty.
- **Human authority at consequential transitions.** The model can propose; accountable humans approve.
- **Benchmark the scaffold, not just the model.** Report model, tools, cost, latency, reliability and scaffold identity.
- **Clean-room composition.** External systems inform mechanisms; incompatible source code is not copied.

## Repository map

```text
src/scientistos/
  models.py             typed scientific objects
  store.py              SQLite graph + tamper-evident event chain
  policy.py             evidence and writing policies
  engine.py             scientific state transitions
  agents/               Scientist and Auditor authorities
  providers/            model adapters and independence routing
  workflows/            connected evidence-first workflows
  modules/
    literature.py       scholarly APIs + reproducible cache
    corpus.py           local FTS5 scientific corpus
    search_strategy.py  search planning + coverage accounting
    citation_search.py  citation-neighborhood expansion
    evidence.py         claim-level verification + independent panels
    novelty.py          conservative prior-art assessment
    prior_art.py        facet-aware novelty graph
    falsification.py    discriminating falsification probes
    discovery.py        hypothesis ranking/evolution
    diversity.py        hypothesis proximity control
    experiment_search.py objective-first search for scorable tasks
    datasets.py         dataset provenance
    statistics.py       preregistered statistical primitives
    preregistration.py  frozen analysis intent
    reproducibility.py  file/tree/environment digests
    replay.py           content-addressed replay packages
    physical_experiments.py external instrument-plan boundary
    branches.py         long-horizon branch scheduling primitive
    context.py          bounded typed graph context
    visualization.py    figure-spec auditing
    figure_artifacts.py rendered artifact lineage/security
    manuscript.py       graph-backed manuscript rendering
    review.py           review schema/dimensions
    peer_review.py      independent cross-family review panel
    integrity.py        deterministic research-graph gate
  sandbox/              execution boundaries
  evals/                benchmark registry and measurement contracts
```

## Current status

ScientistOS v0.6 is an **engineering-complete tournament candidate across the nine declared competitive capabilities**. It is not yet a production replacement for PaperQA2,
PaperOrchestra, ARS, ERA, Robin, Co-Scientist or domain-specialist systems. Superiority is a benchmark
claim and is therefore deliberately deferred until direct held-out comparisons are run.

See [`docs/IMPLEMENTED.md`](docs/IMPLEMENTED.md), [`docs/SOTA_2026.md`](docs/SOTA_2026.md),
[`docs/EVALUATION.md`](docs/EVALUATION.md), and [`docs/ROADMAP.md`](docs/ROADMAP.md).

## v0.6 engineering-complete campaign

The current release deepens and directly benchmarks the nine engines most likely to determine whether a general research system is actually useful: experiment search, federated literature retrieval, full-text/multimodal RAG, broad statistics, causal inference, full-manuscript generation, academic peer review, scientific figure generation, and closed-loop autonomous discovery.

ScientistOS does **not** claim these engines beat specialist systems merely because they exist. `science capabilities` shows the baseline systems, external benchmarks, metrics, and release gate for every capability. See `docs/V05_VICTORY_LEDGER.md` and `docs/V05_TOURNAMENT_RUNBOOK.md`.

v0.5 adds multi-fidelity experiment search, end-to-end OA literature-to-evidence indexing, contextual and multi-hop multimodal RAG, 66 registered statistical/causal methods, evidence-locked submission bundles with compilation validation, grounded claim-centered peer review, reference-driven figure refinement, Bayesian information-gain autonomous discovery, and blind matched external adjudication.



## v0.5 victory enforcement

Version 0.5 makes the user-defined nine-cell table the release authority. The system can be internally healthy while the mission remains incomplete. `science victory-status --strict` returns non-zero until every superiority row has statistically admissible external evidence and the statistical-breadth row has at least proven matched parity.

Run `science capabilities`, `science benchmark-adapters`, and `science victory-status --strict`; see `docs/V05_VICTORY_LEDGER.md`, `docs/V05_SOTA_WAR.md`, and `docs/V05_TOURNAMENT_RUNBOOK.md`.
