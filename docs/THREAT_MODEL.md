# Scientific threat model

ScientistOS assumes capable models can fail coherently and can optimize the wrong proxy very effectively. The system therefore targets failure containment, traceability, and falsifiability rather than merely hallucination reduction.

## Threats

- fabricated, retracted, or mis-scoped citation support;
- retrieved-document prompt injection or malicious embedded instructions;
- plausible but false methodology descriptions;
- code defects that survive self-review;
- data leakage, target leakage, and benchmark contamination;
- post-hoc hypothesis rewriting or outcome switching;
- hidden researcher degrees of freedom and multiple testing;
- reward/proxy hacking in objective experiment search;
- confirmation bias caused by shared model families;
- context compression that drops negative evidence or failed branches;
- uncertainty inflation during synthesis;
- figure/data mismatch and malicious active SVG content;
- claim drift during revision, especially association-to-causation strengthening;
- state corruption across long runs;
- unsafe execution of generated code;
- unsafe or unauthorized physical-instrument actuation;
- cost blow-ups from unconstrained branch search.

## Controls

- typed evidence records and claim lineage;
- append-only hash-chained state events and graph snapshots;
- frozen query/cache and preregistration digests;
- retrieved text wrapped and treated as untrusted data;
- separate Scientist and Auditor authorities;
- cross-family critical evidence and review audits;
- independent reproduction records;
- null/permutation, negative-control, and alternative-explanation falsification probes;
- objective-evaluator-first search with explicit proxy limitations;
- bounded search budgets and information-gain-per-cost scheduling;
- sandboxed code execution with network disabled by default;
- physical actuation only through external adapters with matching human authorization;
- hazardous/regulated actuation excluded from the generic core;
- claim-drift guards for numeric and causal strengthening;
- SVG active-content checks plus figure artifact hashes;
- deterministic schemas and invariant tests;
- benchmark reports that separate model and scaffold effects.

## Residual risks

No graph schema can prove that an uploaded dataset is authentic, that a human authorization is legitimate, or that a model's semantic judgment is correct. Independent reproduction can reproduce a shared mistake. Literature indexes are incomplete and mutable. Objective functions can select scientifically uninteresting or pathological solutions. Human oversight remains required for research-state transitions whose validity cannot be mechanically established.
