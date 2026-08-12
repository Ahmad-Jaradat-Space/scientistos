# ADR 0001: Two persistent reasoning authorities

**Status:** accepted

## Decision
Use exactly two persistent reasoning authorities: Scientist and Auditor. Other capabilities are tools, modules, or temporary skills unless an empirical ablation demonstrates that an independent agent improves held-out scientific outcomes enough to justify the extra coordination surface.

## Rationale
Multi-agent decomposition can improve search and diversity, but additional agents also multiply prompt drift, duplicated state, correlated self-evaluation, and unclear responsibility. Scientific systems need separation between generation and adversarial judgment more than they need many named personas.
