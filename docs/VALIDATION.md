# Local validation record

Date: 2026-08-12 (Australia/Hobart release date)
Version: 0.2.0

The release tree was validated locally with Python 3.13 using:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m compileall -q src scripts
python -m pip install -e . --no-deps --no-build-isolation
science --help
```

Result at packaging time:

- 60 automated tests passed;
- Python compilation passed for `src/` and `scripts/`;
- editable installation succeeded without fetching project dependencies;
- the installed `science` CLI loaded and exposed the expected commands;
- a smoke test created a research graph, verified the event chain, and passed the empty-project graph-integrity gate.

The release CI additionally specifies Ruff checks and Python 3.11, 3.12 and 3.13. Those matrix jobs are configuration in this artifact, not a claim that GitHub-hosted CI has already run for this local build.
