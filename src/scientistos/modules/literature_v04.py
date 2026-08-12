from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote_plus

import httpx

from ..providers.base import ModelProvider
from .literature import LiteratureBackend, Work, canonical_work_key


@dataclass(frozen=True)
class SearchRound:
    query: str
    works: tuple[Work, ...]
    new_keys: tuple[str, ...]
    saturation: float


@dataclass(frozen=True)
class IterativeSearchResult:
    works: tuple[Work, ...]
    rounds: tuple[SearchRound, ...]
    stopped_by_saturation: bool


class FederatedIterativeSearcher:
    def __init__(self, backend: LiteratureBackend):
        self.backend = backend

    async def search(
        self,
        queries: Sequence[str],
        *,
        limit_per_query: int = 30,
        saturation_threshold: float = 0.90,
        min_rounds: int = 2,
    ) -> IterativeSearchResult:
        merged: dict[str, Work] = {}
        rounds = []
        prior = set()
        for q in queries:
            works = await self.backend.search(q, limit=limit_per_query)
            keys = [canonical_work_key(w) for w in works]
            new = tuple(k for k in keys if k not in prior)
            novelty = len(new) / max(1, len(keys))
            saturation = 1 - novelty
            for w, k in zip(works, keys, strict=True):
                merged.setdefault(k, w)
            prior.update(keys)
            rounds.append(SearchRound(q, tuple(works), new, saturation))
            if len(rounds) >= min_rounds and saturation >= saturation_threshold:
                return IterativeSearchResult(tuple(merged.values()), tuple(rounds), True)
        return IterativeSearchResult(tuple(merged.values()), tuple(rounds), False)


class RelevanceReranker:
    """Strict LLM reranker over already-retrieved scholarly candidates."""

    def __init__(self, provider: ModelProvider):
        self.provider = provider

    async def rerank(self, query: str, works: Sequence[Work], *, top_k: int = 20) -> list[Work]:
        packet = [
            {
                "id": canonical_work_key(w),
                "title": w.title,
                "abstract": w.abstract or "",
                "year": w.year,
                "venue": w.venue,
            }
            for w in works
        ]
        raw = await self.provider.complete(
            system="Rank scholarly works for relevance to the scientific query. Return STRICT JSON {ranking:[{id:str,score:0..1,reason:str}]}. Judge relevance, not prestige. Do not invent papers.",
            user=json.dumps({"query": query, "works": packet}, sort_keys=True),
            temperature=0.0,
        )
        v = raw.strip()
        if v.startswith("```"):
            v = "\n".join(v.splitlines()[1:-1]).strip()
        p = json.loads(v)
        allowed = {canonical_work_key(w): w for w in works}
        scored = []
        for row in p.get("ranking", []):
            k = str(row["id"])
            if k in allowed:
                scored.append((float(row["score"]), allowed[k]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [w for _, w in scored[:top_k]]


class FullTextResolver(Protocol):
    async def resolve(self, work: Work) -> str | None: ...


class UnpaywallResolver:
    endpoint = "https://api.unpaywall.org/v2/{doi}"

    def __init__(self, email: str, timeout: float = 30):
        self.email = email
        self.timeout = timeout

    async def resolve(self, work: Work) -> str | None:
        if not work.doi:
            return work.open_access_url
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.get(
                self.endpoint.format(doi=quote_plus(work.doi)), params={"email": self.email}
            )
            if r.status_code != 200:
                return work.open_access_url
            p = r.json()
            best = p.get("best_oa_location") or {}
            return best.get("url_for_pdf") or best.get("url") or work.open_access_url


class EuropePMCBackend:
    endpoint = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def __init__(self, timeout: float = 30):
        self.timeout = timeout

    async def search(self, query: str, limit: int = 20) -> list[Work]:
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.get(
                self.endpoint,
                params={
                    "query": query,
                    "format": "json",
                    "pageSize": min(limit, 1000),
                    "resultType": "core",
                },
            )
            r.raise_for_status()
            rows = r.json().get("resultList", {}).get("result", [])
        out = []
        for x in rows:
            doi = x.get("doi")
            full = x.get("fullTextUrlList", {}).get("fullTextUrl", [])
            oa = next((u.get("url") for u in full if u.get("availability") == "Open access"), None)
            out.append(
                Work(
                    provider_id=str(x.get("id") or ""),
                    title=x.get("title") or "",
                    year=int(x["pubYear"]) if x.get("pubYear") else None,
                    abstract=x.get("abstractText"),
                    doi=doi,
                    url=x.get("journalInfo", {}).get("journal", {}).get("journalUrl"),
                    authors=tuple(
                        a.get("fullName", "") for a in x.get("authorList", {}).get("author", [])
                    ),
                    citation_count=x.get("citedByCount"),
                    venue=x.get("journalTitle"),
                    publication_date=x.get("firstPublicationDate"),
                    open_access_url=oa,
                    provider="europe_pmc",
                    metadata={"pmid": x.get("pmid"), "pmcid": x.get("pmcid")},
                )
            )
        return out
