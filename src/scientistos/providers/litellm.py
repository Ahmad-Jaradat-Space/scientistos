from __future__ import annotations

import base64


class LiteLLMProvider:
    """Optional multi-provider adapter. Imported lazily to keep the core lightweight."""

    def __init__(self, model: str):
        self.model = model

    async def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str:
        try:
            from litellm import acompletion
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install ScientistOS with the 'providers' extra") from exc
        response = await acompletion(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
        )
        return str(response.choices[0].message.content)


class LiteLLMEmbeddingProvider:
    def __init__(self, model: str = "text-embedding-3-large"):
        self.model = model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            from litellm import aembedding
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install ScientistOS with the 'providers' extra") from exc
        response = await aembedding(model=self.model, input=texts)
        rows = sorted(response.data, key=lambda x: getattr(x, "index", 0))
        return [
            list(map(float, row["embedding"] if isinstance(row, dict) else row.embedding))
            for row in rows
        ]


class LiteLLMVisionProvider:
    def __init__(self, model: str):
        self.model = model

    async def analyze_image(
        self, *, image_bytes: bytes, instruction: str, media_type: str = "image/png"
    ) -> str:
        try:
            from litellm import acompletion
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install ScientistOS with the 'providers' extra") from exc
        encoded = base64.b64encode(image_bytes).decode("ascii")
        response = await acompletion(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                        },
                    ],
                }
            ],
            temperature=0.0,
        )
        return str(response.choices[0].message.content)
