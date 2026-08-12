from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .manuscript_v05 import FullManuscript, SectionArtifact


@dataclass(frozen=True)
class ReferenceRecord:
    source_id: str
    title: str
    authors: tuple[str, ...]
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None

    @property
    def bib_key(self) -> str:
        stem = (
            re.sub(r"[^A-Za-z0-9]+", "", self.authors[0].split()[-1] if self.authors else "Source")
            or "Source"
        )
        return f"{stem}{self.year or 'nd'}{hashlib.sha1(self.source_id.encode()).hexdigest()[:6]}"


@dataclass(frozen=True)
class SubmissionBundle:
    root: Path
    tex_path: Path
    bib_path: Path
    manifest_path: Path
    digest: str


def render_submission_bundle(
    manuscript: FullManuscript,
    references: Mapping[str, ReferenceRecord],
    *,
    output_dir: str | Path,
    authors: Sequence[str] = (),
    document_class: str = "article",
) -> SubmissionBundle:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    used_sources = {sid for s in manuscript.sections for sid in s.used_source_ids}
    missing = sorted(used_sources - set(references))
    if missing:
        raise ValueError("missing bibliography metadata for source IDs: " + ", ".join(missing[:10]))
    cited = {sid: references[sid] for sid in used_sources}
    bib = "\n\n".join(_bibtex(r) for r in sorted(cited.values(), key=lambda r: r.bib_key)) + "\n"
    bib_path = root / "references.bib"
    bib_path.write_text(bib, encoding="utf-8")
    lines = [
        f"\\documentclass{{{_safe_class(document_class)}}}",
        "\\usepackage{graphicx}",
        "\\usepackage{booktabs}",
        "\\usepackage[numbers]{natbib}",
        "\\usepackage[hidelinks]{hyperref}",
        "\\begin{document}",
        f"\\title{{{_tex(manuscript.title)}}}",
        f"\\author{{{_tex(', '.join(authors))}}}",
        "\\maketitle",
        "\\begin{abstract}",
        _tex(manuscript.abstract),
        "\\end{abstract}",
    ]
    for section in manuscript.sections:
        # Avoid a duplicate abstract if the generated section set contains one.
        if section.title.casefold() == "abstract":
            continue
        lines.append(f"\\section{{{_tex(section.title)}}}")
        lines.append(_section_tex(section, references))
    if cited:
        lines.append("\\begin{thebibliography}{99}")
        for record in sorted(cited.values(), key=lambda r: r.bib_key):
            lines.append(_bibitem_tex(record))
        lines.append("\\end{thebibliography}")
    lines.append("\\end{document}")
    tex = "\n\n".join(lines) + "\n"
    tex_path = root / "main.tex"
    tex_path.write_text(tex, encoding="utf-8")
    manifest = {
        "title": manuscript.title,
        "quality": manuscript.quality.__dict__,
        "revision_rounds": manuscript.revision_rounds,
        "used_sources": sorted(used_sources),
        "reference_keys": {sid: references[sid].bib_key for sid in sorted(used_sources)},
        "section_claim_ids": {s.title: list(s.used_claim_ids) for s in manuscript.sections},
        "section_method_ids": {s.title: list(s.used_method_ids) for s in manuscript.sections},
        "tex_sha256": hashlib.sha256(tex.encode()).hexdigest(),
        "bib_sha256": hashlib.sha256(bib.encode()).hexdigest(),
    }
    manifest_path = root / "submission-manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    digest = hashlib.sha256((manifest["tex_sha256"] + manifest["bib_sha256"]).encode()).hexdigest()
    return SubmissionBundle(root, tex_path, bib_path, manifest_path, digest)


def _section_tex(section: SectionArtifact, references: Mapping[str, ReferenceRecord]) -> str:
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", section.text) if x.strip()]
    cmap = {c.sentence_id: c for c in section.citation_map}
    out = []
    for i, sent in enumerate(sents, start=1):
        rendered = _tex(sent)
        use = cmap.get(f"S{i}")
        if use and use.source_ids:
            keys = []
            for sid in use.source_ids:
                if sid not in references:
                    raise ValueError(f"missing reference for citation map source {sid}")
                keys.append(references[sid].bib_key)
            rendered += "~\\cite{" + ",".join(dict.fromkeys(keys)) + "}"
        out.append(rendered)
    return " ".join(out)


def _bibitem_tex(r: ReferenceRecord) -> str:
    authors = ", ".join(r.authors) if r.authors else "Unknown author"
    year = str(r.year) if r.year is not None else "n.d."
    venue = f" {r.venue}." if r.venue else ""
    doi = f" DOI: {r.doi}." if r.doi else ""
    return f"\\bibitem{{{r.bib_key}}} {_tex(authors)} ({_tex(year)}). {_tex(r.title)}.{_tex(venue)}{_tex(doi)}"


def _bibtex(r: ReferenceRecord) -> str:
    fields = [f"title = {{{_bib(r.title)}}}", f"author = {{{_bib(' and '.join(r.authors))}}}"]
    if r.year is not None:
        fields.append(f"year = {{{r.year}}}")
    if r.venue:
        fields.append(f"journal = {{{_bib(r.venue)}}}")
    if r.doi:
        fields.append(f"doi = {{{_bib(r.doi)}}}")
    if r.url:
        fields.append(f"url = {{{_bib(r.url)}}}")
    return "@article{" + r.bib_key + ",\n  " + ",\n  ".join(fields) + "\n}"


def _tex(x: str) -> str:
    # Escape plain generated prose; citation commands are inserted only after escaping.
    repl = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in x)


def _bib(x: str) -> str:
    return x.replace("\\", "").replace("{", "").replace("}", "")


def _safe_class(x: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", x):
        raise ValueError("unsafe document class")
    return x


@dataclass(frozen=True)
class CompilationReport:
    success: bool
    pdf_path: Path | None
    log_path: Path
    returncode: int
    warnings: tuple[str, ...]
    pdf_sha256: str | None = None


def compile_submission_bundle(
    bundle: SubmissionBundle,
    *,
    engine: str = "latexmk",
    timeout_seconds: int = 120,
) -> CompilationReport:
    """Compile a submission bundle in a bounded local subprocess.

    Compilation is a document-integrity check, not scientific validation. The command is fixed and
    receives no shell interpolation. Network access is not used by the compiler invocation.
    """
    import shutil
    import subprocess

    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive")
    if engine != "latexmk":
        raise ValueError("only the fixed latexmk compiler is supported")
    exe = shutil.which(engine)
    if not exe:
        raise RuntimeError("latexmk is not installed")
    proc = subprocess.run(
        [exe, "-pdf", "-interaction=nonstopmode", "-halt-on-error", bundle.tex_path.name],
        cwd=bundle.root,
        text=True,
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    log_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    log_path = bundle.root / "compile.log"
    log_path.write_text(log_text, encoding="utf-8", errors="replace")
    pdf = bundle.root / "main.pdf"
    warnings = tuple(
        line.strip()
        for line in log_text.splitlines()
        if "LaTeX Warning:" in line
        or "Package natbib Warning:" in line
        or "Overfull \\hbox" in line
    )
    success = proc.returncode == 0 and pdf.exists() and pdf.stat().st_size > 0
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest() if success else None
    return CompilationReport(
        success, pdf if success else None, log_path, proc.returncode, warnings, digest
    )


def validate_submission_bundle(bundle: SubmissionBundle) -> tuple[str, ...]:
    """Mechanically validate manifest/content hashes and basic LaTeX/bibliography closure."""
    manifest = json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
    tex = bundle.tex_path.read_text(encoding="utf-8")
    bib = bundle.bib_path.read_text(encoding="utf-8")
    issues: list[str] = []
    if hashlib.sha256(tex.encode()).hexdigest() != manifest.get("tex_sha256"):
        issues.append("TeX hash does not match submission manifest")
    if hashlib.sha256(bib.encode()).hexdigest() != manifest.get("bib_sha256"):
        issues.append("BibTeX hash does not match submission manifest")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = set()
    for group in re.findall(r"\\cite\{([^}]+)\}", tex):
        cited.update(x.strip() for x in group.split(",") if x.strip())
    missing = sorted(cited - keys)
    if missing:
        issues.append("citation keys missing from bibliography: " + ", ".join(missing))
    if tex.count("\\begin{document}") != 1 or tex.count("\\end{document}") != 1:
        issues.append("LaTeX document environment is not balanced")
    return tuple(issues)
