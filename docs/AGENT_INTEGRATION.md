# Agent integration

ScientistOS does not drive a coding agent, and a coding agent does not drive ScientistOS. The
useful split is that the agent is the reasoning authority and ScientistOS is the ledger plus the
gate the agent cannot argue its way past.

Three layers connect them. Each works on its own, and they compose.

## 1. Tools

`science-mcp` is a stdio JSON-RPC MCP server with no third-party dependency. It exposes the
research graph as 13 typed tools, including the evidence and claim writes the CLI does not cover.
Every write goes through `ResearchEngine`, so the evidence-ladder contracts still fail closed and
the failure reaches the agent as a structured tool error rather than a stack trace.

| Client | Wiring |
|---|---|
| Claude Code | `.mcp.json` in the repo root |
| Codex | `[mcp_servers.scientistos]` in `~/.codex/config.toml` |
| Anything else | run `.venv/bin/science-mcp` and speak MCP over stdio |

Tools: `research_init`, `research_status`, `research_list_nodes`, `research_impact`,
`research_integrity`, `research_verify_store`, `add_source`, `add_evidence`,
`register_hypothesis`, `add_assumption`, `register_claim`, `corpus_search`, `evidence_prefilter`.

The `science` CLI remains the route for literature search, corpus indexing, replay packaging and
reporting.

## 2. Instructions

`AGENTS.md` holds the operating contract. Codex reads it natively. Claude Code reads `CLAUDE.md`,
which imports it with `@AGENTS.md` so there is one source of truth.

Three skills follow the Agent Skills SKILL.md standard, so the same files work in both clients:

- `research-graph` for the CLI, the MCP tools and the graph lifecycle
- `evidence-first-claims` for the evidence ladder and the Scientist/Auditor split
- `research-integrity-gate` for gate failures and their correct repairs

They activate implicitly from their `description`, so neither client needs to be told to use them.

| Client | Discovery |
|---|---|
| Claude Code | reads `.claude/skills/` from the repo automatically |
| Codex | only auto-discovers `$CODEX_HOME/skills` (default `~/.codex/skills`), which is global |

`sh scripts/install-skills.sh` symlinks the three into the Codex skills directory, so both clients
read the same `SKILL.md` and the copies cannot drift. `--uninstall` removes the links. Because the
Codex install is global rather than per-repo, each description names ScientistOS explicitly and
states when the skill should not fire.

`tests/test_skills.py` enforces the parts of the standard both clients validate: YAML frontmatter,
a name matching the directory, a non-empty description within the 1024-character limit, and no
unexpected frontmatter keys. A malformed SKILL.md otherwise fails silently at load time.

## 3. Gates

Instructions are advisory. These are not.

| Gate | Covers | Install |
|---|---|---|
| `PreToolUse` guard | blocks raw `sqlite3` against the graph | already wired |
| `PostToolUse` log | records every skill and MCP tool use | already wired |
| `Stop` hook | Claude Code sessions | already wired in `.claude/settings.json` |
| `pre-commit` hook | every client, including Codex | `sh scripts/install-git-hooks.sh` |
| CI | pull requests | `.github/workflows/ci.yml` |

The guard exists because raw SQL bypasses the evidence-ladder contracts and the hash-chained
provenance log. It blocks only `sqlite3` against a research graph, not the Python API and not the
FTS corpus. `tests/test_hooks.py` pins exactly what it blocks and allows.

The log answers "did it actually use the tools?" without reading a transcript:

```bash
tail .claude/research-tool-use.log
2026-08-12T11:18:44+00:00 2f6b25e0 skill:research-graph
2026-08-12T11:18:48+00:00 2f6b25e0 mcp:research_status
```

## Invoking a skill explicitly

| Client | Form |
|---|---|
| Claude Code | `/research-graph`, or "use the research-graph skill to ..." |
| Codex CLI | `$research-graph` |
| ChatGPT app | type `@` and pick the skill |

Naming the skill in a sentence is the most reliable form, and it works in both clients. In Claude
Code's headless `-p` mode the `/name` prefix is not routed to the Skill tool, so prefer the
sentence form when scripting.

Both hooks run `science integrity` over every `*.db` in the project and block on a non-zero exit.
The Stop hook honours `stop_hook_active`, so an unrepairable graph cannot trap a session in a loop.

CI runs lint, compile and the full test suite. It cannot check a research graph, because `*.db` is
gitignored and never reaches CI. That is what the pre-commit hook is for.

## The rule that makes this worth having

Repair the graph, never the check. Do not weaken a threshold, delete a failing node, or bypass a
hook to make a conclusion pass. The gates exist because an agent under pressure to finish will
otherwise talk its way past its own evidence.
