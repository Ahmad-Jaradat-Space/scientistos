from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from .literature import Work, normalize_doi


@dataclass(frozen=True)
class WorkCluster:
    canonical: Work
    versions: tuple[Work, ...]
    confidence: float


def _title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.casefold()).strip()


def _surname(a: str) -> str:
    return re.sub(r"[^a-z]", "", a.casefold().split()[-1] if a.split() else "")


def same_scholarly_work(a: Work, b: Work, *, title_threshold: 0.0 | float = 0.94) -> bool:
    da, db = normalize_doi(a.doi), normalize_doi(b.doi)
    if da and db:
        return da == db
    ta, tb = _title(a.title), _title(b.title)
    if not ta or not tb or SequenceMatcher(None, ta, tb).ratio() < title_threshold:
        return False
    if a.year and b.year and abs(a.year - b.year) > 2:
        return False
    aa = {_surname(x) for x in a.authors[:4] if _surname(x)}
    bb = {_surname(x) for x in b.authors[:4] if _surname(x)}
    return not aa or not bb or bool(aa & bb)


def cluster_versions(works: Sequence[Work]) -> tuple[WorkCluster, ...]:
    groups = []
    for w in works:
        placed = False
        for g in groups:
            if same_scholarly_work(g[0], w):
                g.append(w)
                placed = True
                break
        if not placed:
            groups.append([w])
    out = []
    for group in groups:
        # Prefer non-retracted, DOI-bearing, richer metadata, then newer date/citations.
        def rank(w):
            richness = sum(
                bool(x)
                for x in (
                    w.abstract,
                    w.doi,
                    w.url,
                    w.authors,
                    w.venue,
                    w.open_access_url,
                    w.publication_date,
                )
            )
            return (
                w.retracted is False,
                w.retracted is not True,
                bool(w.doi),
                richness,
                int(w.year or 0),
                int(w.citation_count or 0),
            )

        canonical = max(group, key=rank)
        conf = (
            1.0
            if all(
                normalize_doi(x.doi) == normalize_doi(canonical.doi) and canonical.doi
                for x in group
            )
            else min(1.0, 0.85 + 0.03 * (len(group) - 1))
        )
        out.append(WorkCluster(canonical, tuple(group), conf))
    return tuple(out)


def merge_work_metadata(cluster: WorkCluster) -> Work:
    c = cluster.canonical
    versions = cluster.versions

    def first(attr):
        vals = [getattr(x, attr) for x in versions if getattr(x, attr)]
        return vals[0] if vals else getattr(c, attr)

    # Any known retraction is conservative unless a distinct corrected version has been adjudicated separately.
    retracted = (
        True
        if any(x.retracted is True for x in versions)
        else False
        if any(x.retracted is False for x in versions)
        else None
    )
    metadata = dict(c.metadata)
    metadata["version_provider_ids"] = [f"{x.provider}:{x.provider_id}" for x in versions]
    metadata["cluster_confidence"] = cluster.confidence
    return replace(
        c,
        abstract=first("abstract"),
        doi=first("doi"),
        url=first("url"),
        authors=first("authors") or (),
        venue=first("venue"),
        publication_date=first("publication_date"),
        open_access_url=first("open_access_url"),
        citation_count=max((x.citation_count or 0 for x in versions), default=0),
        retracted=retracted,
        metadata=metadata,
    )
