# ScientistOS v0.5 Victory Ledger

The release target is the user's nine-cell table. **A capability is not green because code exists.**

States:

- `BLOCKED`: production engineering path is absent.
- `ENGINEERED`: production path exists and invariant/regression tests pass, but external matched evidence is absent or insufficient.
- `PARITY_PROVEN`: a matched 95% paired comparison establishes non-inferiority. This satisfies only the statistical-breadth `>=` target.
- `SUPERIORITY_PROVEN`: every required benchmark for the capability shows a positive paired 95% confidence interval after matching model, tools, data snapshot, budget and seed. Subjective domains additionally require blind adjudication.

| Capability | Required target | v0.5 packaged state |
|---|---|---|
| Experiment search | ScientistOS > strongest ResearchGym/AIRS baseline | ENGINEERED |
| Literature retrieval | ScientistOS > PaperQA2 | ENGINEERED |
| Full-text/multimodal RAG | ScientistOS > PaperQA2/MRAG leader | ENGINEERED |
| Statistical breadth | ScientistOS >= Open Scholar + better correctness | ENGINEERED |
| Causal inference | ScientistOS > causal-agent leader | ENGINEERED |
| Manuscript generation | ScientistOS > PaperOrchestra | ENGINEERED |
| Academic peer review | ScientistOS > ARS/grounded-review leader | ENGINEERED |
| Figure generation | ScientistOS > PaperBanana | ENGINEERED |
| Autonomous discovery | ScientistOS > AI Scientist-v2/Robin baseline | ENGINEERED |

The table is deliberately not all green in the packaged validation environment because external benchmark datasets/model credentials were not available. `science victory-status --strict` exits non-zero until the evidence is actually present.
