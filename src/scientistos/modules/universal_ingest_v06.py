from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

from .document_ingest import ParsedDocument
from .multimodal_rag import DocumentElement, Modality


def ingest_document(source_id: str, path: str | Path) -> ParsedDocument:
    """Ingest common research artifacts beyond PDF while preserving fine-grained locators."""
    p = Path(path)
    ext = p.suffix.casefold()
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    elements = []
    warnings = []
    if ext in {
        ".txt",
        ".md",
        ".rst",
        ".tex",
        ".py",
        ".r",
        ".jl",
        ".m",
        ".cpp",
        ".c",
        ".h",
        ".java",
        ".js",
        ".ts",
        ".sql",
        ".yaml",
        ".yml",
        ".json",
    }:
        text = p.read_text(encoding="utf-8", errors="replace")
        for i, block in enumerate(_blocks(text)):
            elements.append(
                DocumentElement(
                    source_id,
                    f"block:{i}",
                    Modality.TEXT,
                    f"block {i + 1}",
                    block,
                    metadata={
                        "file": p.name,
                        "code_like": ext
                        in {
                            ".py",
                            ".r",
                            ".jl",
                            ".m",
                            ".cpp",
                            ".c",
                            ".h",
                            ".java",
                            ".js",
                            ".ts",
                            ".sql",
                        },
                    },
                )
            )
    elif ext == ".docx":
        from docx import Document

        doc = Document(p)
        for i, para in enumerate(doc.paragraphs):
            t = " ".join(para.text.split())
            if t:
                elements.append(
                    DocumentElement(
                        source_id,
                        f"para:{i}",
                        Modality.TEXT,
                        f"paragraph {i + 1}",
                        t,
                        metadata={"style": getattr(para.style, "name", None)},
                    )
                )
        for ti, table in enumerate(doc.tables):
            rows = [[c.text for c in row.cells] for row in table.rows]
            text = "; ".join(" | ".join(c for c in row) for row in rows)
            elements.append(
                DocumentElement(
                    source_id,
                    f"table:{ti}",
                    Modality.TABLE,
                    f"table {ti + 1}",
                    text,
                    metadata={"rows": rows},
                )
            )
    elif ext == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(p, read_only=True, data_only=False)
        for ws in wb.worksheets:
            rows = []
            for r in ws.iter_rows(values_only=False):
                vals = []
                for c in r:
                    v = c.value
                    if v is None:
                        vals.append("")
                    elif isinstance(v, str) and v.startswith("="):
                        vals.append(v)
                    else:
                        vals.append(str(v))
                if any(vals):
                    rows.append(vals)
            if rows:
                text = "; ".join(" | ".join(row) for row in rows)
                elements.append(
                    DocumentElement(
                        source_id,
                        f"sheet:{ws.title}",
                        Modality.TABLE,
                        f"worksheet {ws.title}",
                        text,
                        metadata={
                            "sheet": ws.title,
                            "rows": rows[:1000],
                            "truncated_rows": max(0, len(rows) - 1000),
                        },
                    )
                )
        wb.close()
    elif ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(p)
        for si, slide in enumerate(prs.slides, 1):
            chunks = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and str(shape.text).strip():
                    chunks.append(str(shape.text).strip())
            if chunks:
                elements.append(
                    DocumentElement(
                        source_id,
                        f"slide:{si}",
                        Modality.TEXT,
                        f"slide {si}",
                        "\n".join(chunks),
                        metadata={"slide": si},
                    )
                )
    elif ext in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(p.read_text(encoding="utf-8", errors="replace"), "lxml")
        for x in soup(["script", "style", "noscript"]):
            x.decompose()
        for i, node in enumerate(soup.find_all(["p", "li", "h1", "h2", "h3", "table"])):
            text = " ".join(node.get_text(" ", strip=True).split())
            if not text:
                continue
            modality = Modality.TABLE if node.name == "table" else Modality.TEXT
            elements.append(
                DocumentElement(
                    source_id, f"{node.name}:{i}", modality, f"{node.name} {i + 1}", text
                )
            )
    else:
        raise ValueError(f"unsupported document type: {ext or p.name}")
    return ParsedDocument(source_id, tuple(elements), digest, tuple(warnings))


def _blocks(text: str, max_chars: int = 5000) -> Iterable[str]:
    paras = [x.strip() for x in re.split(r"\n\s*\n", text) if x.strip()]
    for para in paras:
        if len(para) <= max_chars:
            yield para
        else:
            for i in range(0, len(para), max_chars):
                yield para[i : i + max_chars]
