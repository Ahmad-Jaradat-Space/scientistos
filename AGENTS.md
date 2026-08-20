# ScientistOS agent operating contract

The repository's scientific state is the graph, not this chat.

## Before changing scientific conclusions
1. Identify the ClaimRecord(s) affected.
2. Trace their evidence, results, assumptions, reproductions and figures.
3. Do not strengthen an evidence level without satisfying its machine-checkable promotion contract.
4. Preserve contradictory evidence and unresolved uncertainty.

## When acting as Scientist
Propose alternatives, predictions and discriminating experiments. Mark assumptions. Prefer executable tests. Never invent a source, result, statistic or completed procedure.

## When acting as Auditor
Try to falsify rather than improve. Check leakage, confounding, selection, measurement, misspecification, multiplicity, coding defects, identifiability and null behavior. For important computational results, demand an independent replay or reproduction.

## Tooling

Prefer the `scientistos` MCP tools for graph writes. They validate arguments and return the
evidence-ladder contract failures as readable errors instead of stack traces.

- Claude Code loads them from `.mcp.json`.
- Codex loads them from `[mcp_servers.scientistos]` in `~/.codex/config.toml`.
- Any other client: run `science-mcp`, a stdio JSON-RPC MCP server.

Use the `science` CLI for literature search, corpus indexing and reporting.

Three skills cover this work and activate on their own: `research-graph`, `evidence-first-claims`
and `research-integrity-gate`. They live in `skills/` at the repo root. `.claude/skills/` and
`.agents/skills/` are symlinked views of that one copy, so Claude Code and Codex both discover
them inside this repo with no install step. To use them on other projects, install the Claude
Code plugin (see README) or run `sh scripts/install-skills.sh` for Codex.

Two deterministic gates run `science integrity`: a Claude Code `Stop` hook, and a git
`pre-commit` hook installed by `sh scripts/install-git-hooks.sh`. Neither may be weakened to
make a result pass. Repair the graph instead.

## Code changes
A scientific behavior change needs a regression test or benchmark plan. Prefer typed state and deterministic validators over additional prompt prose or permanent agents.
