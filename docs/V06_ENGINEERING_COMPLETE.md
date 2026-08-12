# ScientistOS v0.6: engineering-complete tournament candidate

Date: 2026-08-12

## Release condition

v0.6 uses two independent gates:

1. `science engineering-status --strict` must exit 0. This means every known specialist mechanism required to challenge the current reviewed leaders has a runnable implementation path and regression coverage.
2. `science victory-status --strict` must exit 0 before any claim that the nine-capability mission is complete. This requires matched external benchmark evidence.

At release packaging, gate 1 passes and gate 2 deliberately fails because no matched external benchmark records are available in the build environment.

## What changed after v0.5

### Experiment search
- asynchronous Hyperband / successive-halving resource allocation;
- validity floors so invalid high-scoring trials cannot win;
- retry and cost-budget enforcement;
- durable event-sourced work queue with leases, crash recovery, and dead-letter behavior;
- branch resurrection for uncertain, novel dormant research branches.

### Literature retrieval
- multi-view retrieval over original, facet, HyDE, contradiction and quantitative queries;
- weighted reciprocal-rank fusion;
- source caps, modality guarantees and near-duplicate suppression;
- version clustering across DOI/title/author/year metadata;
- conservative propagation of retraction state across clustered versions;
- extraction-quality auditing and scanned-page raster fallback.

### Full-text and multimodal RAG
- budgeted search/gather/answer control loop with reset/recovery;
- universal ingestion for Markdown/text/source code, HTML, DOCX, XLSX and PPTX;
- existing PDF layout/table/figure/VLM ingestion retained;
- rendered-figure semantic-diff contract and quantitative fidelity checks.

### Statistics and causal inference
- method registry expanded to at least 80 methods;
- multinomial and ordinal models;
- zero-inflated Poisson;
- factor analysis;
- Rubin pooling;
- Holm and Benjamini-Yekutieli multiplicity controls;
- Kaplan-Meier and log-rank;
- calibration metrics and nested outer CV;
- Rosenbaum matched-pair hidden-bias bounds;
- SIMEX measurement-error sensitivity;
- selection-bias grids;
- negative-control/placebo battery;
- overlap diagnostics.

### Manuscript generation
- whole-manuscript mechanical integrity audit after section-level generation;
- undeclared-number detection across title/abstract/sections;
- claim-to-section coverage matrix;
- duplicate-sentence and acronym checks;
- optional bounded semantic contradiction audit between sections;
- existing evidence-locked section generation, citation maps, BibTeX, TeX bundle and compile validation retained.

### Peer review
- reviewer calibration objects from gold issue sets;
- reliability-adjusted aggregation;
- semantic issue deduplication without averaging away severe findings;
- consequential-issue recall/precision scoring;
- existing rebuttal and re-review regression checks retained.

### Figures
- semantic-atom diff against the actual rendered image;
- SVG editability/security audit;
- journal dimension presets;
- direct quantitative data-fidelity comparison;
- auditable command-based reference image generator adapter;
- existing retrieve-plan-style-generate-critic-repair loop retained.

### Benchmark rigor
- robust multi-run paired bootstrap superiority analysis;
- Wilcoxon paired direction check;
- win/loss rates;
- Holm familywise correction utility;
- existing cryptographic matched-run fingerprints and blind A/B adjudication retained.

## External-only blocker

The build container has no provider credentials/local frontier model runtime and no full installed upstream benchmark workspaces. Therefore external matched scores cannot be generated here. ScientistOS refuses to substitute internal unit tests or published competitor numbers for a matched tournament.

The remaining mission blocker is therefore **external execution evidence**, not a currently known missing engineering mechanism from the reviewed leaders.
