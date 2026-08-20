# ScientistOS

**Stop your coding agent from inventing science.**

ScientistOS is a set of agent skills plus a small engine that keeps research claims tied to
verifiable evidence. Your agent can only say "X causes Y" once the lineage in the graph actually
supports it. If the evidence is not there, the write fails. Works with Claude Code and Codex.

[![CI](https://github.com/Ahmad-Jaradat-Space/scientistos/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmad-Jaradat-Space/scientistos/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Claude Code](https://img.shields.io/badge/Claude%20Code-plugin-8A63D2.svg)](#install)
[![Codex](https://img.shields.io/badge/Codex-skills-000000.svg)](#install)

---

## Install

**Claude Code**, as a plugin:

```
/plugin marketplace add Ahmad-Jaradat-Space/scientistos
/plugin install scientistos@scientistos
```

**Codex**, from a clone:

```bash
git clone https://github.com/Ahmad-Jaradat-Space/scientistos
cd scientistos && sh scripts/install-skills.sh
```

Then install the engine the skills drive:

```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[dev]'
science init "Does aerosol loading bias VLBI group delay?"
science status
```

That is the whole setup. The skills activate on their own when a task touches a research
question, a paper search, an experiment, or a scientific conclusion.

## The problem

Ask any coding agent to research something and it will read a few papers, run an analysis, and
write you a confident paragraph. The paragraph lives in chat. Nothing behind it is checkable.
Nobody can tell which sentence came from a real source, which came from one noisy run, and which
the model simply filled in because the sentence needed an ending.

ScientistOS moves the scientific state out of chat and into a typed graph.

| Without | With |
|---|---|
| "The literature shows aerosol loading causes delay bias." | A claim node at E1, descriptive, with the source, the page locator, the verbatim excerpt, and a `single site` qualifier attached. |
| A conclusion you have to take on trust. | A conclusion with a digest you can quote and an audit anyone can rerun. |
| Contradicting papers get summarized away. | Counter-evidence is stored as an `opposes` edge and blocks a silent overclaim. |

The rule the whole project is built around: **the graph is the scientific state, chat is not.**

## The three skills

| Skill | Triggers on | What it does |
|---|---|---|
| **`research-graph`** | "find papers on", "what does the literature say", "index this PDF", "show the research status" | Runs the graph. Search and ingest literature, index a local corpus, trace what depends on a node, export a snapshot, package a run for replay. |
| **`evidence-first-claims`** | "record this finding", "is this claim supported", "can we say X causes Y", "write up the results" | Records sources, evidence, hypotheses and claims at the evidence level the lineage supports. Splits the Scientist role from the Auditor role. |
| **`research-integrity-gate`** | "integrity check failed", "the hook is blocking me", "is this ready to share" | Repairs a failing integrity gate, provenance chain, or replay verification. Never weakens a check to get green. |

They activate on their own. You do not have to remember they exist, which is the point.

## The evidence ladder

Enforced in code, not in a prompt. `register_claim` raises rather than quietly passing.

| Level | What the lineage must show |
|---|---|
| **E0** | Nothing. Speculation, clearly labelled as such. |
| **E1** | A real source with a locator and a verified excerpt. |
| **E2** | An actual result, not just a reading of someone else's. |
| **E3** | That result carries explicit uncertainty. |
| **E4** | Every supporting result has an independent reproduction. |
| **E5** | Two distinct experiments corroborate. |

A causal claim needs E4 or higher. You cannot get to "causes" from three papers and one run.
The honest answer at that point is "is associated with", and the engine will hold you to it.

The four verification flags on a piece of evidence (`existence`, `locator`, `entailment`,
`scope_match`) are an assertion that someone actually read the passage. Flipping them to clear a
gate is the one thing the skills tell an agent never to do.

## What runs underneath

```text
ResearchQuestion
   │
   ├── motivates ──────────────> Hypothesis
   │                               │
   │                               ├── tested_by ──> Experiment ──> RunManifest ──> Result
   │                               └── challenged_by ─> Audit
   │
Source <── derived_from ── Evidence ── supports/opposes ──> Claim
                                                             │
                                                             ├── depends_on ─> Assumption
                                                             └── appears_in ──> ManuscriptSection
```

- **An immutable SQLite graph** with a hash-chained event log, so tampering is detectable.
- **Literature adapters** for Semantic Scholar, OpenAlex and Crossref, with a reproducible cache.
- **A local FTS5 corpus** for your own PDFs, Markdown, LaTeX, CSV and JSON.
- **Prompt-injection isolation.** Retrieved paper text is data. It never becomes an instruction.
- **A Docker sandbox** with networking off and a human approval gate before any experiment runs.
- **Content-addressed replay packages**, so someone else can reproduce a result without you.
- **Two deterministic gates** running `science integrity`: a Claude Code `Stop` hook so a session
  cannot end on a broken graph, and a git pre-commit hook so nothing broken gets committed.

A manuscript is a rendering of verified graph state. It is not where the state lives.

## A short tour

```bash
science init "Does source structure explain VGOS delay residuals?"
science query-plan "VGOS source structure group-delay residuals" --facet geodesy
science lit-ingest "VGOS source structure group-delay residuals" --provider all --limit 25
science corpus-add src_abc123 papers/smith2024.pdf
science corpus-search "group delay source structure"
science evidence-prefilter "source structure increases group-delay bias"
science integrity        # exits non-zero on a broken graph
science impact clm_7f2   # what else breaks if this claim is demoted
```

Two honest limits, stated by the tools themselves. Search tells you a paper exists and nothing
about whether it supports your claim. The lexical pre-filter shortlists passages for you to read
and is explicitly forbidden from certifying entailment. Neither one settles support. A person or
a cross-model panel does.

## What this is not

- Not a "swarm of agents writes you a paper" framework. It is the opposite bet: fewer agents,
  more typed state, deterministic checks that fail closed.
- Not a production replacement for PaperQA2, Robin, Co-Scientist or domain specialists.
  Superiority is a benchmark claim, so it stays unclaimed until direct comparisons are run.
  `science capabilities` prints the baselines, benchmarks and release gate for each capability.
- Not a way to make weak evidence look strong. Every mechanism here points the other way.

## Works with

ScientistOS is standalone. It needs no other tool and makes no assumptions about
where your evidence comes from.

It does pair naturally with a hypothesis generator, because the two halves are
complementary: one proposes candidate ideas, the other decides what you are
allowed to claim from them.

| | |
|---|---|
| [co-scientist-plugin](https://github.com/Ahmad-Jaradat-Space/co-scientist-plugin) | Runs a multi-agent research engine from your coding agent: generates hypotheses, reviews them, ranks them in an Elo tournament. Its reviews already carry claim, url and excerpt per source, which is the shape this graph ingests. |

The dependency only runs one way. That plugin can feed this graph; nothing here
depends on it, and ScientistOS keeps working with no research engine installed
at all.

## Docs

| | |
|---|---|
| [Agent integration](docs/AGENT_INTEGRATION.md) | MCP tools, hooks, and client setup |
| [Architecture](docs/ARCHITECTURE.md) | How the graph, engine and modules fit |
| [Implemented](docs/IMPLEMENTED.md) | Feature-by-feature status |
| [Threat model](docs/THREAT_MODEL.md) | Injection, sandboxing, trust boundaries |
| [Evaluation](docs/EVALUATION.md) | Benchmarks and how claims get tested |
| [Roadmap](docs/ROADMAP.md) | What is next |

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). The house rule is
the same one the software enforces: a scientific behaviour change needs a regression test or a
benchmark plan, not more prompt prose.

```bash
uv pip install -e '.[dev]'
PYTHONPATH=src pytest -q     # 229 tests
ruff format --check src tests
```

## License

MIT. See [LICENSE](LICENSE).
