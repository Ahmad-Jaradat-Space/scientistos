# Security

ScientistOS treats model-generated code as untrusted.

- Use the Docker sandbox for computational execution.
- Network access is disabled by default in `DockerSandbox`.
- The core project does not execute wet-lab, clinical, human-subject, or physical-instrument actions.
- API secrets must be supplied by environment variables and must never be stored in the research graph.
- A Docker container is a risk-reduction boundary, not a perfect security boundary. For hostile multi-tenant workloads, use stronger VM/microVM isolation.
