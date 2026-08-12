# Contributing

Changes that affect scientific judgment require an evaluation plan.

1. State the scientific failure mode being addressed.
2. Add or identify a held-out benchmark or seeded-defect suite.
3. Freeze the scoring rule before inspecting test results.
4. Report accuracy together with reliability, cost, latency, and model/scaffold configuration.
5. Prefer deterministic checks over LLM judges when both are possible.
6. Preserve raw pre-adjudication outputs when model judges are used.

No change may weaken claim lineage, provenance, or human-gate defaults merely to improve task completion rate.
