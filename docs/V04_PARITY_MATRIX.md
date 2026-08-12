# ScientistOS v0.4 parity/superiority matrix

Version 0.4 changes the development rule: **no new broad capability area is added until the nine specialist fronts have production paths and external comparison hooks**.

There are two gates per capability:

- **Engineering gate**: production path exists, deterministic invariants are tested, and the capability can be exercised through real provider/sandbox adapters.
- **External evidence gate**: matched-model, matched-tool, matched-budget head-to-head evaluation has been run on an external benchmark with repeated trials, retained raw artifacts, uncertainty, and blind adjudication where required.

A green engineering gate is not a SOTA claim.

| Capability | v0.4 specialist implementation | Direct baseline | External benchmark(s) | Engineering gate | External evidence gate |
|---|---|---|---|---|---|
| Experiment search | parallel best-first/UCB search; bounded LLM code mutation; sandbox objective evaluator; validity floor; budget scheduling; failure memory; checkpointable world state | AI Scientist-v2; ResearchGym/ERA-style search | ResearchGym, InnovatorBench, ScienceAgentBench | **GREEN** | **PENDING EXTERNAL RUN** |
| Literature retrieval | S2/OpenAlex/Crossref/Europe PMC federation; OA resolver; iterative saturation; BM25+dense hybrid; MMR diversity; model reranking; citation expansion; frozen queries | PaperQA2 | AutoResearchBench, AstaBench | **GREEN** | **PENDING EXTERNAL RUN** |
| Full-text/multimodal RAG | semantic hybrid retrieval; modality-specific late fusion; PDF elements; structured tables; VLM figure/table extraction; visual-claim enforcement; atomic evidence/source citations | PaperQA2 multimodal; MRAG systems | Chart-MRAG, UniDoc-Bench, PAPERMIND | **GREEN** | **PENDING EXTERNAL RUN** |
| Statistical methods breadth | 40-method registry; frequentist, Bayesian, multilevel, time-series, survival, meta, spatial, signal, ML/robustness; executable diagnostics and uncertainty | Open Scholar; expert R/Python | AstaBench, SciAgentBench + seeded suites | **GREEN** | **PENDING EXTERNAL RUN** |
| Causal inference | exact trail-based d-separation; minimal backdoor sets; front-door checks; ATE/IPW/matching/AIPW/DML/TMLE; IV/RD/DiD/synthetic control; event study; mediation; balance/negative-control diagnostics | Open Scholar; causal-agent baselines | CausalGame + seeded bias suites | **GREEN** | **PENDING EXTERNAL RUN** |
| Full manuscript generation | argument graph; journal profile; outline optimizer; complete evidence-bound manuscript draft; iterative critic/refiner; strict claim/source allowlist; LaTeX renderer | PaperOrchestra; ARS | PaperWritingBench | **GREEN** | **PENDING EXTERNAL RUN** |
| Academic peer review | claim-centered attack graph; atomic weakness types; multiple independent reviewers; consequential-claim targeting; falsification-test requests; existing round/regression workflow | ARS; Reviewer3/ReviewGrounder-style systems | ReviewBench, PRAIB | **GREEN** | **PENDING EXTERNAL RUN** |
| Figure generation | deterministic data plots incl. forest/calibration; content hashes; editable diagrams; conceptual Planner→Generator→VLM Critic loop; semantic/readability/editability scores | PaperBanana; PaperVizAgent/Crafter | PaperBananaBench, CraftBench/FEP-style fidelity | **GREEN** | **PENDING EXTERNAL RUN** |
| Real autonomous discovery | persistent world model; known/uncertain/contradicted/falsified/failed states; parallel budget scheduler; negative-result memory; hypothesis/experiment cycle; explicit stop rules; physical-action authorization boundary | Robin; AI Scientist-v2 | ResearchClawBench, SciAgentArena, AIRS-Bench, LifeSciBench | **GREEN** | **PENDING EXTERNAL RUN** |

## Why external cells are not marked green in this release

The execution environment used to build v0.4 cannot resolve external GitHub/package-index hosts from the container, and no benchmark datasets, benchmark containers, provider credentials, or leader baselines were mounted locally. ScientistOS therefore **does not manufacture benchmark wins** from published leaderboard numbers.

The repository now includes:

- `scientistos.evals.external.ADAPTERS` for nine external benchmark workspaces;
- standard `results.json` ingestion;
- matched-budget/raw-artifact requirements;
- paired treatment-vs-baseline comparisons with 95% confidence intervals;
- non-inferiority and strict superiority decisions;
- public absolute reference gates only where a defensible published scalar target is available.

Once real benchmark outputs are mounted, those records can turn external cells green without changing the scoring code.

## Victory rule

A named competitor is beaten only when all of the following are true:

1. same foundation model where technically possible;
2. equivalent tool/data access;
3. matched token/compute/cost budget;
4. at least three aligned replicates, more where stochastic variance is large;
5. 95% confidence interval of paired improvement is above zero for superiority, or above a predeclared non-inferiority margin for parity;
6. failure/abstention rate is reported;
7. scientific-integrity and reproducibility metrics do not regress;
8. raw outputs are retained;
9. subjective metrics use blind or independent adjudication.

The intended sequence is **parity first, then superiority by exploiting the shared scientific graph**.
