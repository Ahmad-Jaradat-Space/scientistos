# Implemented capability matrix — v0.5

A checked item means working code plus automated tests. It does **not** mean the external benchmark has been won.

## Scientific state and integrity

- [x] typed immutable scientific graph and relations
- [x] hash-chained event provenance and graph digest
- [x] downstream impact tracing
- [x] E0–E5 evidence promotion invariants
- [x] counter-evidence and retraction-aware integrity gates
- [x] uncertainty propagation and figure/result lineage

## Literature retrieval and full text

- [x] Semantic Scholar, OpenAlex, Crossref, and Europe PMC federation
- [x] Semantic Scholar snippet/citation-neighborhood support
- [x] DOI/title canonical deduplication
- [x] Unpaywall OA full-text resolver
- [x] iterative multi-facet search with capture-recapture-style saturation/completeness diagnostics
- [x] frozen SQLite search cache
- [x] BM25 ranking
- [x] dense embedding provider support
- [x] deterministic offline hashed-dense fallback
- [x] hybrid BM25+dense ranking
- [x] MMR-style source/modality diversity
- [x] strict model reranker contract
- [x] pseudo-relevance query expansion
- [x] local FTS5 corpus, OA full-text acquisition, layout-aware PDF/HTML ingestion and persistent dense embedding cache
- [x] retrieved-content prompt-injection isolation
- [x] claim-level lexical + cross-family semantic verification
- [ ] AutoResearchBench/PaperQA2 head-to-head executed

## Multimodal RAG

- [x] modality-preserving text/caption/equation/figure/table elements
- [x] LiteLLM-compatible VLM adapter
- [x] structured VLM scientific visual analysis schema
- [x] numeric/axis/uncertainty extraction contract
- [x] structured Markdown table evidence
- [x] semantic hybrid retriever + query-context evidence summarization/reranking + multi-hop follow-up search
- [x] late multimodal fusion and source diversity
- [x] atomic scientific answer schema with evidence/source IDs
- [x] hard visual-evidence requirement for visual claims
- [ ] Chart-MRAG/UniDoc direct benchmark executed

## Experiment search and execution

- [x] objective UCB search
- [x] parallel multi-fidelity best-first/UCB search with branching and successive promotion
- [x] budget, validity-floor, failure-penalty scheduling
- [x] bounded LLM code mutator
- [x] sandbox machine-readable objective evaluator
- [x] Pareto experiment portfolio and information-gain scheduling
- [x] Docker execution boundary and human authorization
- [x] code/data/environment/output digests
- [x] reproduction and replay packages
- [x] persistent failed-experiment memory, checkpoints, and content-preserving candidate traces
- [ ] ResearchGym/InnovatorBench matched run executed

## Statistical methods

- [x] 66-method registry across 12 families
- [x] Welch/paired tests, Mann–Whitney, ANOVA, Kruskal, chi-square/Fisher
- [x] Pearson/Spearman, permutation/bootstrap, multiplicity controls, effect sizes
- [x] OLS-HC3, cluster robust OLS, Huber RLM, quantile regression
- [x] logistic, Poisson, negative-binomial GLMs
- [x] mixed effects and GEE
- [x] conjugate Bayesian linear regression + Bayesian logistic Laplace approximation
- [x] Cox proportional hazards
- [x] ARIMA, Holt-Winters, spectral analysis and nonlinear spline prediction
- [x] random-effects meta-analysis
- [x] spectral density and spatial Moran's I
- [x] power/sample-size, multiple imputation, latent-class/mixture models, PCA/PLS, specification curves and observed-variable path models
- [x] preregistration and explicit method assumptions/diagnostics
- [ ] external expert numerical benchmark executed

## Causal inference

- [x] graph ancestors/descendants/trails
- [x] d-separation
- [x] minimal backdoor adjustment-set enumeration
- [x] front-door condition check
- [x] adjusted ATE, propensity scores, IPW, matching
- [x] AIPW, cross-fitted DML, TMLE and orthogonal CATE forest
- [x] binary-outcome TMLE
- [x] DiD and placebo DiD
- [x] IV/2SLS, Bartik IV, RD/fuzzy RD, bunching and panel fixed effects
- [x] synthetic control
- [x] event-study dynamic effects + staggered cohort-time DiD avoiding already-treated controls
- [x] product-method mediation
- [x] standardized balance diagnostics
- [x] negative-control outcome diagnostic
- [x] E-value sensitivity summary
- [ ] CausalGame matched benchmark executed

## Manuscript generation

- [x] evidence-bound section writer
- [x] argument map
- [x] journal profile contract
- [x] model-generated outline constrained to verified claims
- [x] complete manuscript generation constrained to claims/sources/figures/methods with numerical grounding
- [x] iterative critic/refinement rounds
- [x] missing-evidence refusal
- [x] uncertainty/causal qualifier preservation rules
- [x] claim-drift guard
- [x] sentence-level citations, verified BibTeX, LaTeX submission bundle, content hashes, compilation and closure validation
- [ ] PaperWritingBench blind comparison executed

## Peer review

- [x] dynamic review dimensions
- [x] cross-family structured review panel + targeted claim-grounding retrieval
- [x] claim-centered attack graph
- [x] atomic attack types: novelty/evidence/statistics/causal/method/repro/contradiction/figure/reporting
- [x] consequential-claim identification
- [x] requested evidence and falsification test per finding
- [x] review-round/regression traceability
- [x] consequential issue recall metric
- [ ] ReviewBench/PRAIB matched evaluation executed

## Figures

- [x] deterministic 300-DPI line/scatter/errorbar figures
- [x] forest and calibration plots
- [x] data/code/artifact hash lineage
- [x] accessibility/figure-spec audits
- [x] editable deterministic SVG diagrams
- [x] reference retrieval → semantic plan → style synthesis → conceptual generator → rendered-image VLM critic → repair
- [x] VLM critic inspects actual rendered image
- [x] semantic/readability/editability scoring loop
- [ ] PaperBananaBench/Craft-style direct comparison executed

## Autonomous discovery

- [x] provider-backed hypotheses and experiment proposals
- [x] Observe→Hypothesize→Prior art→Design→Execute→Analyze→Falsify→Update control plane
- [x] persistent world model states: known/uncertain/contradicted/falsified/untested/promising/failed
- [x] parallel experiment scheduling under budget
- [x] negative-result/failure memory
- [x] checkpoint save/load
- [x] pre-execution outcome likelihoods, Bayesian belief update and expected-information-gain experiment ranking
- [x] explicit stopping rules
- [x] physical/external action human authorization boundary
- [ ] ResearchClawBench/SciAgentArena matched evaluation executed

## Evaluation

- [x] external benchmark registry
- [x] external workspace adapters spanning all nine victory fronts
- [x] standard external result records
- [x] model/scaffold/budget/raw-artifact fields
- [x] paired treatment/control comparison
- [x] cryptographic comparison fingerprints + 95% paired CI non-inferiority/superiority gates
- [x] sandbox benchmark stdout/stderr digests
- [x] blind randomized A/B adjudication packets for manuscript/review/figure comparisons
- [ ] upstream benchmark datasets mounted and executed in this build environment
- [ ] public frozen held-out evaluation server

## v0.6 depth closure

The executable `science engineering-status --strict` gate now checks all nine competitive capability families. v0.6 adds multi-view RRF retrieval, universal Office/HTML/code ingestion, agentic evidence-search recovery, Hyperband scheduling, event-sourced long-run recovery, 80+ registered methods, expanded causal sensitivity analysis, global manuscript auditing, calibrated peer-review aggregation, and rendered semantic-diff figure checks. These are engineering-readiness claims only. External superiority remains governed by the victory ledger.
