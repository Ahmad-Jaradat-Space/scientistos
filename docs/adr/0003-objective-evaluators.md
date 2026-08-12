# ADR 0003: Objective evaluators before model judges

**Status:** accepted

## Decision
When a scientific task has an executable or deterministic evaluator, optimize and gate against that evaluator before any LLM-based preference score.

## Examples
- unit/property tests for code;
- metric thresholds for optimization;
- exact numeric reproduction checks;
- schema and provenance checks;
- image/data correspondence checks when computable.

LLM judges are reserved for irreducibly semantic judgments and must disclose model, prompt, evidence, replicates, disagreement, and adjudication.
