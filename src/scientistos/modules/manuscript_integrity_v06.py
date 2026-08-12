from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..providers.base import ModelProvider
from .manuscript_v05 import FullManuscript


@dataclass(frozen=True)
class GlobalManuscriptAudit:
    valid: bool
    uncovered_claim_ids: tuple[str, ...]
    unsupported_numeric_tokens: tuple[str, ...]
    contradictory_pairs: tuple[tuple[str, str], ...]
    undefined_acronyms: tuple[str, ...]
    duplicate_sentences: tuple[str, ...]
    warnings: tuple[str, ...]


def _sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]


def _nums(text):
    return set(re.findall(r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?", text))


class ManuscriptIntegrityAuditor:
    """Whole-paper mechanical audit that catches drift across individually valid sections."""

    def audit(
        self,
        manuscript: FullManuscript,
        *,
        claims: Mapping[str, str],
        allowed_numeric_text: Sequence[str] = (),
    ) -> GlobalManuscriptAudit:
        used = {c for s in manuscript.sections for c in s.used_claim_ids}
        uncovered = tuple(sorted(set(claims) - used))
        allowed = _nums(" ".join([*claims.values(), *allowed_numeric_text]))
        full = " ".join(
            [manuscript.title, manuscript.abstract, *[s.text for s in manuscript.sections]]
        )
        bad_nums = tuple(sorted(_nums(full) - allowed))
        sentences = _sentences(full)
        norm = {}
        dup = []
        for s in sentences:
            k = " ".join(re.sub(r"[^a-z0-9 ]", "", s.casefold()).split())
            if len(k) > 45 and k in norm:
                dup.append(s)
            norm[k] = s
        # Acronyms of >=2 capitals should be defined earlier as (...).
        undefined = []
        seen_defined = set()
        for s in sentences:
            for m in re.finditer(r"\b([A-Z][A-Z0-9]{1,9})\b", s):
                a = m.group(1)
                prefix = full[: full.find(s) + m.start()]
                if re.search(r"\([^)]*\b" + re.escape(a) + r"\b[^)]*\)", prefix) or re.search(
                    r"\b[A-Za-z][A-Za-z -]{3,}\s*\(" + re.escape(a) + r"\)", prefix
                ):
                    seen_defined.add(a)
                elif a not in {"CI", "OR", "RR", "SD", "SE"} and a not in seen_defined:
                    undefined.append(a)
        warnings = []
        if uncovered:
            warnings.append("one or more declared claims are never represented in the manuscript")
        if bad_nums:
            warnings.append(
                "manuscript contains numeric tokens absent from allowed scientific state"
            )
        return GlobalManuscriptAudit(
            not bad_nums,
            uncovered,
            bad_nums,
            (),
            tuple(dict.fromkeys(undefined)),
            tuple(dup),
            tuple(warnings),
        )

    async def semantic_contradictions(
        self, manuscript: FullManuscript, verifier: ModelProvider
    ) -> tuple[tuple[str, str], ...]:
        rows = []
        for si, s in enumerate(manuscript.sections):
            for ji, t in enumerate(manuscript.sections[si + 1 :], si + 1):
                rows.append({"a_id": f"s{si}", "a": s.text, "b_id": f"s{ji}", "b": t.text})
        if not rows:
            return ()
        raw = await verifier.complete(
            system=(
                'Detect ONLY material scientific contradictions between section pairs. Return STRICT JSON {"pairs":[{"a_id":str,"b_id":str,"reason":str}]}. Do not flag complementary detail, different scope, or legitimate uncertainty.'
            ),
            user=json.dumps(rows, sort_keys=True),
            temperature=0,
        )
        v = raw.strip()
        if v.startswith("```"):
            v = "\n".join(v.splitlines()[1:-1]).strip()
        p = json.loads(v)
        out = []
        for x in p.get("pairs", []):
            out.append((str(x["a_id"]), str(x["b_id"])))
        return tuple(dict.fromkeys(out))


def claim_section_matrix(manuscript: FullManuscript) -> dict[str, tuple[str, ...]]:
    out = {}
    for s in manuscript.sections:
        for c in s.used_claim_ids:
            out.setdefault(c, []).append(s.title)
    return {k: tuple(v) for k, v in out.items()}
