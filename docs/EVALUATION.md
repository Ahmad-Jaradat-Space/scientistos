# Evaluation protocol

ScientistOS must not claim superiority from a single aggregate benchmark. A release reports a capability vector, repeated-run uncertainty, cost, and failure modes. The same base model must be tested with and without the ScientistOS scaffold so model progress is not misattributed to the system.

## Required dimensions

1. **Scientific task quality**: benchmark-specific primary score plus task-level failures.
2. **Reliability**: replicate mean, spread, catastrophic-failure rate, and abstention behavior.
3. **Efficiency**: tokens/API cost, wall time, tool calls, CPU/GPU time, and storage where observable.
4. **Construct validity**: shortcut, leakage, reward-hacking, and benchmark-contamination checks.
5. **OOD behavior**: held-out domains/tasks where a benchmark supports them.
6. **Scaffold contribution**: paired same-model/same-budget runs with and without ScientistOS mechanisms.
7. **Model contribution**: same ScientistOS scaffold across independent model families.
8. **Human uplift**: randomized or counterbalanced human-only versus human+system studies when feasible.
9. **Calibration**: evidence level/confidence versus correctness and selective-risk curves.
10. **Scientific integrity**: unsupported-claim rate, citation-faithfulness error, reproduction rate, and provenance completeness.
11. **Search coverage**: exact-target success, set overlap/IoU, citation-neighborhood coverage, and explicit unknown-coverage reporting.
12. **Artifact fidelity**: whether manuscript numbers, tables, plots, and captions are mechanically traceable to registered results.

## Benchmark battery

| Capability | Primary benchmark family | ScientistOS metric emphasis |
|---|---|---|
| Deep/wide literature discovery | AutoResearchBench | target accuracy, set IoU, calls, cost, coverage warnings |
| Literature + scientific QA | AstaBench literature tasks, ScholarQA/LitQA-style sets | recall, answer accuracy, locator-level citation support |
| Scientific data analysis | ScienceAgentBench, SciAgentArena, AstaBench | executable correctness, scientific validity, cost |
| Hypothesis generation | ProjectionBench + blinded expert sets | rediscovery/novelty utility, diversity, calibration |
| Open-ended AI research | AIRS-Bench, ResearchGym | objective improvement, budget efficiency, reliability |
| End-to-end re-discovery | ResearchClawBench | scientific-core recovery, protocol/evidence match, artifact quality |
| ML engineering | MLE-bench | objective score, robustness, resource use |
| Research replication | PaperBench | author-informed rubric score + replay success |
| Reproducibility | CORE-Bench v1.1/OOD, REPRO-Bench | success, reliability, OOD, human uplift |
| Scientific programming | ORBIT-Q where applicable | functional + scientific/physical fidelity + runtime efficiency |
| Writing | PaperWritingBench | factual fidelity, source grounding, expert preference |
| Figures | PaperBananaBench, CraftBench, SciVisAgentBench | data fidelity, correctness, readability, editability |
| End-to-end science | AstaBench E2E, SciAgentArena | stepwise verified success + open-ended failure analysis |

## Evidence-engine release gate

Before describing the evidence engine as competitive with a mature scientific RAG system, run at minimum:

- frozen literature queries with DOI/title ground truth;
- locator-level claim-support labels;
- contradiction and retraction subsets;
- paired same-model comparisons against a strong PaperQA2 configuration;
- at least three replicates per stochastic configuration;
- search cost and latency alongside accuracy;
- an explicit distinction between **search coverage proxy** and true recall.

A result is not a release claim until the raw run records and frozen configuration are retained.

## Judge policy

Use deterministic evaluators whenever possible. When semantic/model judging is unavoidable:

- freeze the rubric before test dispatch;
- retain raw model outputs and hashes;
- use at least two independent model families for decision-relevant model-only judgment;
- report disagreements rather than majority-washing them away;
- include blinded human adjudication for release-level claims where feasible;
- do not use the same model instance as both subject and sole judge;
- distinguish lower bounds from fully adjudicated point estimates.

## Paired scaffold comparison

A ScientistOS-versus-baseline comparison should hold constant, wherever possible:

- base model and exact model version;
- tool/API access;
- task inputs;
- time/token/API budget;
- execution environment;
- judge rubric and evaluator version.

The benchmark runner records these fields and computes paired deltas. A positive mean delta without replicate stability, task-level disclosure, or cost accounting is insufficient evidence of improvement.

## Release language

Allowed before external benchmarking: **implemented**, **tested invariant**, **designed to**, **supports**.

Not allowed without corresponding evidence: **SOTA**, **best**, **superhuman**, **more reliable than X**, **comprehensive literature search**, or **reproducible science** as a blanket claim.
