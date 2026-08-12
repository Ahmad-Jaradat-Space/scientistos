from __future__ import annotations


class MockProvider:
    """Deterministic provider for tests and offline development."""

    def __init__(self, response: str = "{}"):
        self.response = response
        self.calls: list[dict[str, object]] = []

    async def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str:
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        return self.response
