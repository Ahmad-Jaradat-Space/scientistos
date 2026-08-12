# External benchmarking protocol for v0.4

## Standard score artifact

Each upstream benchmark run should be converted into a small `results.json` inside its benchmark workspace:

```json
{
  "scores": [0.41, 0.44, 0.43, 0.45],
  "metric": "primary benchmark metric",
  "model": "same-model-control",
  "budget": {"tokens": 0, "cost_usd": 0.0, "wall_seconds": 0},
  "raw_artifacts": "path/or/content-digest"
}
```

ScientistOS does not require upstream benchmarks to change their native outputs. A thin converter may produce this artifact after the native scorer finishes.

## Paired evaluation

For each task/seed pair run:

1. baseline scaffold + model;
2. ScientistOS scaffold + the same model;
3. equivalent tools and information access;
4. same hard budget;
5. same benchmark version and task subset.

Store both `ExternalBenchmarkRecord`s and use `paired_parity(...)`. A single run can never establish superiority.

## External benchmark fronts

- Experiment search: ResearchGym, InnovatorBench, ScienceAgentBench.
- Literature: AutoResearchBench and AstaBench literature tasks.
- Multimodal RAG: Chart-MRAG and UniDoc-Bench.
- Statistics: Asta/SciAgent data-analysis tasks plus seeded numerical gold suites.
- Causal: CausalGame and explicit confounding/selection/measurement-error synthetic suites.
- Writing: PaperWritingBench with blind human preference and claim-faithfulness side metrics.
- Review: ReviewBench and PRAIB, emphasizing consequential/atomic weakness recall at matched false-positive rate.
- Figures: PaperBananaBench plus numerical/semantic fidelity metrics.
- Autonomous discovery: ResearchClawBench, SciAgentArena, AIRS-Bench, ResearchGym/PaperBench as appropriate.

## Published reference facts used to set the bar

These are **context, not ScientistOS measurements**:

- CausalGame (ICML 2026) reports no evaluated frontier agent above its win threshold; the best listed survival score is about 68%, with causal-rubric credit remaining very low.
- Chart-MRAG (ACL 2026) reports that unified multimodal embedding retrieval is weak in chart settings and that even ground-truth retrieval leaves substantial answer-generation headroom.
- ResearchGym reports a sharp capability/reliability gap: its GPT-5 agent improved the provided baseline in only 1/15 evaluations and completed 26.5% of subtasks on average.
- PaperOrchestra's PaperWritingBench contains 200 reverse-engineered top-tier papers and reports large human-preference margins over autonomous writing baselines.
- ReviewBench evaluates 145,021 human/AI review comments and emphasizes consequential engagement with major claims rather than review-looking prose.
- PaperBench's original best tested scaffold achieved 21.0% average replication score, demonstrating that research replication is still far from solved.

Reference identifiers are tracked in `docs/SOTA_2026.md`.
