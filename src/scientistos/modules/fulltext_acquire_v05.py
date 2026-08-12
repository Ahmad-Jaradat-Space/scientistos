from __future__ import annotations

import hashlib
import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .literature import Work, canonical_work_key
from .literature_v04 import FullTextResolver


@dataclass(frozen=True)
class AcquiredFullText:
    source_id: str
    url: str
    path: Path
    media_type: str
    sha256: str
    byte_count: int


class SafeFullTextAcquirer:
    """Acquire open scholarly full text with content hashing, size limits, and URL hardening.

    Only resolver-returned HTTPS resources are fetched. The acquirer rejects localhost/direct private
    IP URLs, unsupported content types, oversized responses, and suspicious redirect targets. It does
    not bypass publisher authentication or access controls.
    """

    def __init__(
        self,
        *,
        timeout: float = 45.0,
        max_bytes: int = 80_000_000,
        user_agent: str = "ScientistOS/0.5 scholarly-fulltext",
    ):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.user_agent = user_agent

    async def acquire(
        self, work: Work, resolver: FullTextResolver, *, output_dir: str | Path
    ) -> AcquiredFullText | None:
        url = await resolver.resolve(work)
        if not url:
            return None
        _validate_public_https(url)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        async with (
            httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True, headers={"User-Agent": self.user_agent}
            ) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            _validate_public_https(str(response.url))
            ctype = (response.headers.get("content-type") or "").split(";")[0].strip().casefold()
            if ctype not in {"application/pdf", "text/html", "application/xhtml+xml", "text/plain"}:
                raise ValueError(
                    f"unsupported scholarly full-text content type: {ctype or 'unknown'}"
                )
            claimed = response.headers.get("content-length")
            if claimed and int(claimed) > self.max_bytes:
                raise ValueError("full-text response exceeds size limit")
            chunks = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > self.max_bytes:
                    raise ValueError("full-text response exceeds size limit")
                chunks.append(chunk)
        raw = b"".join(chunks)
        digest = hashlib.sha256(raw).hexdigest()
        ext = ".pdf" if ctype == "application/pdf" else (".html" if "html" in ctype else ".txt")
        source_id = canonical_work_key(work)
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", source_id)[:80] or "source"
        path = out / f"{safe}_{digest[:12]}{ext}"
        path.write_bytes(raw)
        return AcquiredFullText(source_id, str(response.url), path, ctype, digest, len(raw))


def _validate_public_https(url: str) -> None:
    p = urlparse(url)
    if p.scheme.casefold() != "https" or not p.hostname:
        raise ValueError("only HTTPS scholarly full-text URLs are allowed")
    host = p.hostname.casefold().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValueError("local full-text host refused")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
        raise ValueError("non-public IP full-text URL refused")
