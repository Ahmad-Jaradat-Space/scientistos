# ScientistOS architecture

## 1. Core rule

**The scientific graph is authoritative.** Conversation state, agent memory, manuscript prose, and
figures are views over that graph.

```text
                                 HUMAN SCIENTIST
                                      │
                         goals / constraints / approvals
                                      │
                  ┌───────────────────┴───────────────────┐
                  │                                       │
             SCIENTIST                                AUDITOR
        propose / analyse / code             falsify / verify / reproduce
                  │                                       │
                  └───────────────────┬───────────────────┘
                                      ▼
                         IMMUTABLE SCIENTIFIC GRAPH
                                      │
        ┌───────────────┬─────────────┼──────────────┬───────────────┐
        ▼               ▼             ▼              ▼               ▼
     Sources         Evidence     Hypotheses      Experiments       Claims
        │               │             │              │               │
        │               │             │          RunManifest         │
        │               │             │              │               │
        └───────> support/oppose       └──────────> Results ──────────┘
                                                      │
                                               Reproductions
                                                      │
                                      ┌───────────────┴───────────────┐
                                      ▼                               ▼
                                   Figures                        Manuscript
```

## 2. Authority model

Only two persistent model roles exist:

### Scientist
May:
- propose hypotheses;
- plan analyses;
- write computational code;
- synthesize verified state;
- propose next experiments.

May not:
- promote unsupported claims;
- self-certify evidence;
- bypass human execution gates;
- erase counter-evidence;
- strengthen evidence class during writing.

### Auditor
May:
- attack assumptions;
- verify claim-evidence alignment;
- request discriminating tests;
- independently reproduce computational results;
- block scientific promotion.

The Auditor is not a second author. Its purpose is adversarial checking.

## 3. Evidence architecture

```text
                  broad query plan
                       │
          ┌────────────┼─────────────┐
          ▼            ▼             ▼
   Semantic Scholar  OpenAlex     Crossref
          │            │             │
          └────────────┴─────────────┘
                       │
                canonical dedupe
                       │
              frozen search cache
                       │
              citation expansion
                       │
                 local corpus
                       │
             retrieval candidates
                       │
           lexical deterministic filter
                       │
        cross-family semantic verification
                       │
              EvidenceRecord nodes
                  ↙             ↘
             supports          opposes
                  ↘             ↙
                      Claim
```

Retrieval and entailment are deliberately different stages.

## 4. Evidence promotion

- **E0**: no support required; idea only.
- **E1**: claim-level verified literature support with source and locator.
- **E2**: internal result lineage.
- **E3**: E2 + uncertainty/statistical support.
- **E4**: every supporting result independently reproduced.
- **E5**: E4 + distinct corroborating experiments/evidence streams.

A higher language-model confidence score can never substitute for a missing evidence level.

## 5. Search and novelty

Search plans intentionally include:
- direct query;
- terminology/secondary-evidence query;
- benchmark/SOTA query;
- limitations/failure-mode query;
- optional domain facets.

Search reports track:
- query yield;
- provider diversity;
- duplicates;
- coverage proxy;
- warnings.

Citation expansion supplies depth. No finite literature search proves global novelty, so novelty
confidence is capped by search coverage.

## 6. Computational experimentation

```text
Hypothesis
   │
ExperimentSpec
   │
HumanDecision: approve_experiment_execution
   │
Sandbox execution
   │
RunManifest
   ├─ command
   ├─ code tree digest
   ├─ input digests
   ├─ environment digest
   ├─ stdout/stderr digests
   └─ output digests
   │
Result
   │
Independent replay / reproduction
```

Scorable tasks can additionally use evolutionary or UCB-style objective search. The objective search
optimizes the declared score only. Scientific interpretation remains downstream.

## 7. Statistical contract

Confirmatory analyses should bind:
- estimand;
- outcome/predictors;
- null hypothesis;
- alpha and sidedness;
- assumptions;
- missing-data strategy;
- multiplicity strategy;
- exclusion rules;
- stopping rule;
- sensitivity analyses.

The preregistration object is hashable and exportable. Exploratory analyses are allowed but must not
be silently relabeled confirmatory.

## 8. Long-horizon branching

Research branches expose:
- expected information gain;
- evidence deficit;
- novelty potential;
- expected cost;
- attempts/status.

The scheduler can prioritize information gain per cost with an exploration bonus. This is a scheduling
heuristic, not a scientific score.

## 9. Writing and review

The manuscript renderer reads ClaimRecord nodes. Literature-backed sentences receive source + locator
anchors directly from EvidenceRecord nodes. Unsupported claims render as `[MISSING EVIDENCE: ...]`.

Peer review uses risk-relevant dimensions rather than fixed fake reviewer personas. Model-only
release-level review requires at least two model families. Divergent or severe findings are surfaced;
review is advisory and never modifies graph state silently.

## 10. Security boundary

Retrieved scientific text is untrusted. It is wrapped as data and scanned for common prompt-injection
patterns. Network-disabled Docker is the default computational sandbox. Real-world laboratory,
clinical, human-subject and instrument actions remain outside autonomous execution.

## 11. Integrity gate

The deterministic graph audit checks at least:
- event-chain integrity;
- claim lineage;
- evidence verification;
- supporting-source retraction status;
- E3 uncertainty;
- run-manifest provenance;
- figure lineage;
- counter-evidence qualification warnings.

## 12. Benchmark philosophy

No single aggregate “AI scientist score” is accepted. ScientistOS reports a capability vector:
quality, reliability, cost, latency, OOD performance, calibration, integrity, model identity, scaffold
identity and human uplift where feasible.
