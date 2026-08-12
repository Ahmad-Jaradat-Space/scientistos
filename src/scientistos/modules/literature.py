from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol
from urllib.parse import quote_plus

import httpx

_DOI_PREFIX = re.compile(r"^https?://(dx\.)?doi\.org/", re.I)


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    value = _DOI_PREFIX.sub("", doi.strip()).lower()
    return value or None


@dataclass(frozen=True)
class Work:
    provider_id: str
    title: str
    year: int | None = None
    abstract: str | None = None
    doi: str | None = None
    url: str | None = None
    authors: tuple[str, ...] = ()
    citation_count: int | None = None
    venue: str | None = None
    publication_date: str | None = None
    open_access_url: str | None = None
    retracted: bool | None = None
    provider: str = "unknown"
    metadata: dict[str, object] = field(default_factory=dict)


class LiteratureBackend(Protocol):
    async def search(self, query: str, limit: int = 20) -> list[Work]: ...


def canonical_work_key(work: Work) -> str:
    doi = normalize_doi(work.doi)
    if doi:
        return f"doi:{doi}"
    title = re.sub(r"[^a-z0-9]+", " ", work.title.lower()).strip()
    return f"title:{title}"


class SemanticScholarBackend:
    """Adapter over Semantic Scholar's official Academic Graph relevance search API."""

    endpoint = "https://api.semanticscholar.org/graph/v1/paper/search"

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        self.api_key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        self.timeout = timeout

    async def search(self, query: str, limit: int = 20) -> list[Work]:
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        fields = (
            "title,year,authors,abstract,url,externalIds,citationCount,openAccessPdf,"
            "venue,publicationDate"
        )
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(
                self.endpoint,
                params={
                    "query": query.replace("-", " "),
                    "limit": min(limit, 100),
                    "fields": fields,
                },
                headers=headers,
            )
            response.raise_for_status()
            data = response.json().get("data", [])
        works: list[Work] = []
        for item in data:
            external = item.get("externalIds") or {}
            oa = item.get("openAccessPdf") or {}
            works.append(
                Work(
                    provider_id=item["paperId"],
                    title=item.get("title") or "",
                    year=item.get("year"),
                    abstract=item.get("abstract"),
                    doi=normalize_doi(external.get("DOI")),
                    url=item.get("url"),
                    authors=tuple(a.get("name", "") for a in item.get("authors", [])),
                    citation_count=item.get("citationCount"),
                    venue=item.get("venue"),
                    publication_date=item.get("publicationDate"),
                    open_access_url=oa.get("url"),
                    provider="semantic_scholar",
                    metadata={"externalIds": external},
                )
            )
        return works


class SemanticScholarSnippetBackend:
    """Full-text snippet search where S2 has indexed source text.

    Snippets are evidence candidates, not automatically verified evidence.
    """

    endpoint = "https://api.semanticscholar.org/graph/v1/snippet/search"

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        self.api_key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        self.timeout = timeout

    async def search_snippets(self, query: str, limit: int = 10) -> list[dict[str, object]]:
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(
                self.endpoint,
                params={"query": query, "limit": min(limit, 100)},
                headers=headers,
            )
            response.raise_for_status()
            return list(response.json().get("data", []))


class CrossrefBackend:
    endpoint = "https://api.crossref.org/works"

    def __init__(self, *, mailto: str | None = None, timeout: float = 30.0):
        self.mailto = mailto or os.getenv("CROSSREF_MAILTO")
        self.timeout = timeout

    async def search(self, query: str, limit: int = 20) -> list[Work]:
        params: dict[str, object] = {
            "query.bibliographic": query,
            "rows": min(limit, 1000),
            "select": "DOI,title,author,published,container-title,is-referenced-by-count,URL,type,update-to,relation",
        }
        if self.mailto:
            params["mailto"] = self.mailto
        headers = {
            "User-Agent": f"ScientistOS/0.2 ({self.mailto})" if self.mailto else "ScientistOS/0.2"
        }
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            response = await client.get(self.endpoint, params=params)
            response.raise_for_status()
            items = response.json().get("message", {}).get("items", [])
        works: list[Work] = []
        for item in items:
            title_parts = item.get("title") or []
            venue_parts = item.get("container-title") or []
            date_parts = ((item.get("published") or {}).get("date-parts") or [[]])[0]
            year = int(date_parts[0]) if date_parts else None
            publication_date = _date_from_parts(date_parts)
            authors = tuple(
                " ".join(filter(None, [a.get("given"), a.get("family")])).strip()
                for a in item.get("author", [])
            )
            # Crossref update/relation metadata can signal retractions/corrections but is heterogeneous.
            relation = item.get("relation") or {}
            update_to = item.get("update-to") or []
            retracted: bool | None = None
            relation_text = str(relation).lower() + str(update_to).lower()
            if "retract" in relation_text:
                retracted = True
            works.append(
                Work(
                    provider_id=item.get("DOI") or item.get("URL") or "",
                    title=(title_parts[0] if title_parts else ""),
                    year=year,
                    doi=normalize_doi(item.get("DOI")),
                    url=item.get("URL"),
                    authors=authors,
                    citation_count=item.get("is-referenced-by-count"),
                    venue=(venue_parts[0] if venue_parts else None),
                    publication_date=publication_date,
                    retracted=retracted,
                    provider="crossref",
                    metadata={
                        "type": item.get("type"),
                        "relation": relation,
                        "update_to": update_to,
                    },
                )
            )
        return works


class OpenAlexBackend:
    endpoint = "https://api.openalex.org/works"

    def __init__(
        self, *, api_key: str | None = None, mailto: str | None = None, timeout: float = 30.0
    ):
        self.api_key = api_key or os.getenv("OPENALEX_API_KEY")
        self.mailto = mailto or os.getenv("OPENALEX_MAILTO") or os.getenv("CROSSREF_MAILTO")
        self.timeout = timeout

    async def search(self, query: str, limit: int = 20) -> list[Work]:
        params: dict[str, object] = {"search": query, "per-page": min(limit, 100)}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.mailto:
            params["mailto"] = self.mailto
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(self.endpoint, params=params)
            response.raise_for_status()
            items = response.json().get("results", [])
        works: list[Work] = []
        for item in items:
            ids = item.get("ids") or {}
            authorships = item.get("authorships") or []
            primary = item.get("primary_location") or {}
            source = primary.get("source") or {}
            oa = item.get("open_access") or {}
            doi = normalize_doi(item.get("doi") or ids.get("doi"))
            abstract = _decode_openalex_abstract(item.get("abstract_inverted_index"))
            works.append(
                Work(
                    provider_id=str(item.get("id") or ""),
                    title=item.get("display_name") or item.get("title") or "",
                    year=item.get("publication_year"),
                    abstract=abstract,
                    doi=doi,
                    url=item.get("id"),
                    authors=tuple(
                        (a.get("author") or {}).get("display_name", "") for a in authorships
                    ),
                    citation_count=item.get("cited_by_count"),
                    venue=source.get("display_name"),
                    publication_date=item.get("publication_date"),
                    open_access_url=oa.get("oa_url") or primary.get("pdf_url"),
                    retracted=item.get("is_retracted"),
                    provider="openalex",
                    metadata={"type": item.get("type"), "ids": ids},
                )
            )
        return works


class CompositeLiteratureBackend:
    def __init__(self, *backends: LiteratureBackend):
        self.backends = backends

    async def search(self, query: str, limit: int = 20) -> list[Work]:
        if not self.backends:
            return []
        results = await asyncio.gather(
            *(backend.search(query, limit=limit) for backend in self.backends),
            return_exceptions=True,
        )
        merged: dict[str, Work] = {}
        for result in results:
            if isinstance(result, Exception):
                continue
            for work in result:
                key = canonical_work_key(work)
                previous = merged.get(key)
                if previous is None or _richness(work) > _richness(previous):
                    merged[key] = work
        return sorted(merged.values(), key=_priority, reverse=True)[:limit]


def semantic_scholar_search_url(query: str) -> str:
    return f"https://www.semanticscholar.org/search?q={quote_plus(query)}"


def _date_from_parts(parts: list[object]) -> str | None:
    try:
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 1
        day = int(parts[2]) if len(parts) > 2 else 1
        return date(year, month, day).isoformat()
    except (ValueError, TypeError, IndexError):
        return None


def _decode_openalex_abstract(index: object) -> str | None:
    if not isinstance(index, dict) or not index:
        return None
    positions: list[tuple[int, str]] = []
    for token, idxs in index.items():
        if not isinstance(token, str) or not isinstance(idxs, list):
            continue
        for idx in idxs:
            if isinstance(idx, int):
                positions.append((idx, token))
    if not positions:
        return None
    return " ".join(token for _, token in sorted(positions))


def _richness(work: Work) -> int:
    return sum(
        bool(x)
        for x in (work.abstract, work.doi, work.url, work.authors, work.venue, work.open_access_url)
    )


def _priority(work: Work) -> tuple[int, int, int]:
    return (int(work.retracted is False), int(work.citation_count or 0), int(work.year or 0))


class SemanticScholarCitationBackend:
    """Citation-neighborhood adapter over Semantic Scholar's official Graph API."""

    base = "https://api.semanticscholar.org/graph/v1/paper"

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        self.api_key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        self.timeout = timeout

    async def references(self, work: Work, limit: int = 20) -> list[Work]:
        return await self._neighbors(work, "references", "citedPaper", limit)

    async def citations(self, work: Work, limit: int = 20) -> list[Work]:
        return await self._neighbors(work, "citations", "citingPaper", limit)

    async def _neighbors(
        self, work: Work, endpoint: str, nested_key: str, limit: int
    ) -> list[Work]:
        paper_id = self._paper_id(work)
        if not paper_id:
            return []
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        fields = "title,year,authors,abstract,url,externalIds,citationCount,venue,publicationDate,openAccessPdf"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(
                f"{self.base}/{quote_plus(paper_id)}/{endpoint}",
                params={"limit": min(limit, 1000), "fields": fields},
                headers=headers,
            )
            if response.status_code == 404:
                return []
            response.raise_for_status()
            rows = response.json().get("data", [])
        out: list[Work] = []
        for row in rows:
            item = row.get(nested_key) or {}
            if not item:
                continue
            out.append(_work_from_s2_item(item))
        return out

    @staticmethod
    def _paper_id(work: Work) -> str | None:
        if work.provider == "semantic_scholar" and work.provider_id:
            return work.provider_id
        doi = normalize_doi(work.doi)
        return f"DOI:{doi}" if doi else None


def _work_from_s2_item(item: dict[str, object]) -> Work:
    external = item.get("externalIds") or {}
    if not isinstance(external, dict):
        external = {}
    oa = item.get("openAccessPdf") or {}
    if not isinstance(oa, dict):
        oa = {}
    authors = item.get("authors") or []
    author_names: list[str] = []
    if isinstance(authors, list):
        for author in authors:
            if isinstance(author, dict):
                author_names.append(str(author.get("name") or ""))
    return Work(
        provider_id=str(item.get("paperId") or ""),
        title=str(item.get("title") or ""),
        year=int(item["year"]) if isinstance(item.get("year"), int) else None,
        abstract=str(item.get("abstract")) if item.get("abstract") is not None else None,
        doi=normalize_doi(external.get("DOI") if isinstance(external, dict) else None),
        url=str(item.get("url")) if item.get("url") else None,
        authors=tuple(author_names),
        citation_count=int(item["citationCount"])
        if isinstance(item.get("citationCount"), int)
        else None,
        venue=str(item.get("venue")) if item.get("venue") else None,
        publication_date=str(item.get("publicationDate")) if item.get("publicationDate") else None,
        open_access_url=str(oa.get("url")) if oa.get("url") else None,
        provider="semantic_scholar",
        metadata={"externalIds": external},
    )


class CachedLiteratureBackend:
    """SQLite cache wrapper for reproducible literature discovery.

    By default cached responses are immutable and reused indefinitely. `refresh=True` explicitly
    creates a new snapshot. This makes benchmark and review reruns inspectable rather than silently
    depending on a changing upstream index.
    """

    def __init__(
        self,
        backend: LiteratureBackend,
        cache_path: str,
        *,
        namespace: str | None = None,
        refresh: bool = False,
    ):
        import sqlite3

        self.backend = backend
        self.cache_path = cache_path
        self.namespace = namespace or backend.__class__.__name__
        self.refresh = refresh
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS literature_cache ("
                "cache_key TEXT PRIMARY KEY, namespace TEXT NOT NULL, query TEXT NOT NULL, "
                "request_limit INTEGER NOT NULL, response_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )

    async def search(self, query: str, limit: int = 20) -> list[Work]:
        import dataclasses
        import hashlib
        import json
        import sqlite3

        material = f"{self.namespace}\0{query}\0{limit}".encode()
        key = hashlib.sha256(material).hexdigest()
        if not self.refresh:
            with sqlite3.connect(self.cache_path) as conn:
                row = conn.execute(
                    "SELECT response_json FROM literature_cache WHERE cache_key=?", (key,)
                ).fetchone()
            if row:
                payload = json.loads(row[0])
                return [
                    Work(**{**item, "authors": tuple(item.get("authors", ()))}) for item in payload
                ]
        works = await self.backend.search(query, limit=limit)
        payload = [dataclasses.asdict(w) for w in works]
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO literature_cache(cache_key,namespace,query,request_limit,response_json) "
                "VALUES (?,?,?,?,?)",
                (key, self.namespace, query, limit, json.dumps(payload, sort_keys=True)),
            )
        return works
