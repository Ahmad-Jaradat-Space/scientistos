# v0.5 Tournament Runbook

## Non-negotiable comparison contract

Each ScientistOS/control pair must share:

1. benchmark and item order;
2. exact foundation model/version;
3. model context/tool access;
4. frozen data snapshot digest;
5. token, cost, wall-time, tool-call and compute budgets;
6. random seed;
7. raw artifact retention.

The comparison fingerprint is computed from those fields. Runs with different fingerprints cannot be paired.

For manuscript, peer-review and figure tasks, outputs must be randomized into anonymous A/B packets and independently adjudicated before unblinding.

## Benchmark output contract

Each benchmark wrapper writes `results.json` containing an aligned per-item score array:

```json
{"scores": [0.0, 1.0, 0.5]}
```

Keep detailed predictions, logs and generated artifacts under the configured artifacts directory. The local runner snapshots both before the other scaffold can overwrite the workspace.

## Run one pair

```bash
PYTHONPATH=src python scripts/run_tournament_pair.py \
  config/my-autoresearchbench-pair.json \
  --output victory-autoresearchbench.json
```

Or use the Python `LocalBenchmarkRunner` directly.

After generating records for all required benchmarks:

```bash
science victory-status --record victory-autoresearchbench.json --record ... --strict
```

Exit code `0` means the user's entire victory table is satisfied. Exit code `2` means the mission is incomplete.

## Required benchmark fronts

- Experiment search: ResearchGym + AIRS-Bench-equivalent matched task sets.
- Literature retrieval: AutoResearchBench + Asta literature tasks; PaperQA2 is the named control.
- Multimodal RAG: Chart-MRAG + UniDoc-Bench + PAPERMIND; PaperQA2/MRAG leader is control.
- Statistical breadth: Asta analysis + seeded expert-verified statistical tasks; Open Scholar/expert scripts are control.
- Causal inference: CausalGame + seeded causal DGPs; strongest admissible agent control.
- Manuscript: PaperWritingBench; PaperOrchestra control; blind paired human adjudication.
- Peer review: ReviewBench; ARS/grounded-review control; blind consequential-issue evaluation.
- Figures: PaperBananaBench + FEPBench; PaperBanana control; blind evaluation plus mechanical data-fidelity audit.
- Autonomous discovery: ResearchClawBench + ResearchGym + SciAgentArena; AI Scientist-v2/Robin-style controls where task-compatible.

## Failure loop

A losing row is not averaged away. Save its item-level residuals and classify the failure into retrieval, planning, tool use, reasoning, statistics, evidence grounding, resource management, formatting, or evaluator mismatch. Patch only the demonstrated failure, then rerun the same frozen pair.
