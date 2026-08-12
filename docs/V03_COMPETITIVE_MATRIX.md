# ScientistOS v0.3 competitive capability matrix

ScientistOS does not equate feature presence with state of the art. Each target below has an external comparison contract. A capability is **implemented** when its core code path and invariants exist. It is **SOTA-validated** only after a reproducible head-to-head run beats the strongest named baseline under matched model/tool/budget conditions.

| Capability | v0.3 implementation | Baseline systems | External targets | SOTA claim status |
|---|---|---|---|---|
| Experiment search | objective UCB tree search; multi-objective experiment portfolio; Pareto pruning; falsification power; information gain/cost; stopping | AI Scientist-v2; ERA/ResearchGym-style objective search | ResearchGym; ScienceAgentBench; AIRS-Bench | implemented, not yet benchmark-won |
| Literature retrieval | Semantic Scholar/OpenAlex/Crossref federation; query plans; citation expansion; frozen search cache; local corpus | PaperQA2 | AutoResearchBench; AstaBench | implemented, not yet benchmark-won |
| Full-text/multimodal RAG | PDF page text + captions + equations + image hashes; modality-specific retrieval; late fusion; source diversity; visual-required retrieval; citation-bound answer generation | PaperQA2 multimodal; document MRAG systems | Chart-MRAG; UniDoc-Bench; PAPERMIND | implemented, not yet benchmark-won |
| Statistical methods | preregistration, multiplicity, bootstrap, effect sizes, robust OLS, GLM, mixed effects, rank/permutation tests, meta-analysis, power, method registry | Open Scholar; expert scripts | AstaBench; ScienceAgentBench + seeded numerical suites | implemented, breadth materially expanded |
| Causal inference | DAG common-cause surfacing, adjusted ATE, DiD/placebo, IV, RD, AIPW, E-value; assumptions and diagnostics are returned with estimates | Open Scholar; causal-agent baselines | CausalGame + seeded confounding/selection/measurement-error cases | implemented, not yet benchmark-won |
| Full manuscript generation | IMRaD planning; graph/evidence-bound generation; strict claim/figure IDs; missing-evidence refusal; claim drift gate | PaperOrchestra; ARS | PaperWritingBench | implemented, generation quality not yet benchmark-won |
| Academic peer review | dynamic dimensions; cross-family review; methodology/statistics/evidence/reproducibility/causal/figure review; round traceability and regression detection | ARS; ScholarPeer/Reviewer3-style systems | ReviewBench | implemented, not yet benchmark-won |
| Figure generation | reproducible 300-DPI quantitative plots, uncertainty plots, figure audit, artifact hashes, editable SVG conceptual diagrams | PaperBanana; PaperVizAgent; Crafter | PaperBananaBench; CraftBench | quantitative provenance advantage implemented; generative aesthetics not yet benchmark-won |
| Real autonomous discovery | provider-backed competing hypotheses + experiment proposals; deterministic Observe→Hypothesize→Prior art→Design→Execute→Analyze→Falsify→Update loop; negative-result retention; stopping; human authorization for physical/external action | Robin; AI Scientist-v2 | ResearchClawBench; SciAgentArena; LifeSciBench; AIRS-Bench | runnable control plane, not yet end-to-end benchmark-won |

## Non-negotiable release rule

No README badge or documentation may call ScientistOS “best”, “SOTA”, or superior to a named competitor for a capability until the corresponding benchmark record includes:

1. same underlying foundation model where possible;
2. same or explicitly normalized tool access;
3. matched compute/token/cost budget;
4. repeated runs and uncertainty;
5. raw outputs retained;
6. independent or blind adjudication for subjective metrics;
7. failure and abstention rates;
8. provenance/reproducibility metrics alongside headline quality.

The target is not to win by writing more fluent output. The target is to improve **scientific validity per unit cost**.
