# Local validation record — v0.4.0

Build date: 2026-08-12

Validation performed in the supplied execution container:

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python -m compileall -q src
```

Result: **109 local tests pass with no warnings in the final run**.

Additional checks:

- package version bumped to 0.4.0;
- semantic/VLM providers are optional and import lazily;
- no benchmark superiority flag can be produced without matched external records;
- external benchmark container/network execution was not possible because the build container had no outbound DNS access and no benchmark datasets/provider keys were mounted.

This record validates code invariants, not external scientific performance.

Package install note: `pip install -e . --no-build-isolation` attempted dependency resolution and failed because outbound DNS/PyPI access is disabled in the build container. Direct source execution (`PYTHONPATH=src`) and CLI validation succeed.
