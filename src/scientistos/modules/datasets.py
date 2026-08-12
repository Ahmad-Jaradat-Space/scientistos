from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .reproducibility import sha256_file


@dataclass(frozen=True)
class DatasetManifest:
    path: str
    sha256: str
    size_bytes: int
    row_count: int | None = None
    columns: tuple[str, ...] = ()
    role: str = "analysis_input"
    license: str | None = None
    source: str | None = None
    sensitive: bool = False
    metadata: dict[str, object] = field(default_factory=dict)


def manifest_dataset(
    path: str | Path, *, role: str = "analysis_input", sensitive: bool = False
) -> DatasetManifest:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    row_count: int | None = None
    columns: tuple[str, ...] = ()
    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            columns = tuple(header or ())
            row_count = sum(1 for _ in reader)
    return DatasetManifest(
        path=str(p),
        sha256=sha256_file(p),
        size_bytes=p.stat().st_size,
        row_count=row_count,
        columns=columns,
        role=role,
        sensitive=sensitive,
    )
