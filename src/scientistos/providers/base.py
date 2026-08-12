from __future__ import annotations

from typing import Protocol


class ModelProvider(Protocol):
    async def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str: ...


class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class VisionProvider(Protocol):
    async def analyze_image(
        self, *, image_bytes: bytes, instruction: str, media_type: str = "image/png"
    ) -> str: ...
