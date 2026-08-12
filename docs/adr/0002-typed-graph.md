# ADR 0002: Typed graph is canonical state

**Status:** accepted

## Decision
The manuscript and conversation transcript are views. The canonical project state is a typed graph with immutable nodes and hash-chained events.

## Consequences
- long-horizon work does not depend on context-window memory;
- evidence and counter-evidence can coexist;
- invalidating one result can propagate to dependent claims;
- model providers can change without changing project truth state.
