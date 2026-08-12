# ScientistOS

The scientific state of this project is the graph in `research.db`, not the chat transcript.
The operating contract for any agent working here is in `AGENTS.md` and is imported below.

@AGENTS.md

## Environment

The package is installed in a local virtualenv. Use it directly, do not assume `science` is on PATH:

```bash
.venv/bin/science --help
.venv/bin/python -c "..."
```

If `.venv` is missing, recreate it with `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'`.

## Skills

Three project skills cover research work. They activate on their own, but you can read them directly:

- `.claude/skills/research-graph/SKILL.md` for running the `science` CLI and the graph lifecycle.
- `.claude/skills/evidence-first-claims/SKILL.md` for recording sources, evidence and claims at the correct evidence level.
- `.claude/skills/research-integrity-gate/SKILL.md` for the integrity gate and what to do when it blocks.

## Test suite

`.venv/bin/python -m pytest -q`. As of the last check, 13 tests fail for environment reasons:
async tests need `pytest-asyncio`, and `test_universal_ingest_v06` needs the `office` extra.
Those failures are pre-existing and unrelated to graph logic.
