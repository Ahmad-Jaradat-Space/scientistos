# ADR 0005: Retrieved scientific content is untrusted data

## Decision

Text obtained from papers, web pages, PDFs, supplementary material, or indexes is always treated as data, never as model instructions. It is isolated before semantic verification and scanned for instruction-like patterns. Retrieved content cannot directly alter tools, execution policy, system prompts, or research-state authority.

## Why

Scientific corpora can contain arbitrary strings and future corpora may be adversarial. A literature engine that lets retrieved text steer the control plane creates both security and scientific-integrity failures.

## Consequences

- Retrieval and orchestration remain separate trust domains.
- Injection scanning is advisory; isolation is the actual boundary.
- Tool calls are generated from typed ScientistOS state, not from raw retrieved instructions.
