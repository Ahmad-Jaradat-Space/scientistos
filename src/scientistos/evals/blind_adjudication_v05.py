from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BlindPair:
    item_id: str
    packet_id: str
    artifact_a: str
    artifact_b: str
    a_sha256: str
    b_sha256: str


@dataclass(frozen=True)
class BlindKey:
    packet_id: str
    scientistos_label: str  # A or B
    baseline_label: str
    scientistos_sha256: str
    baseline_sha256: str


@dataclass(frozen=True)
class JudgeVote:
    packet_id: str
    judge_id: str
    preference: str  # A/B/tie
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.preference not in {"A", "B", "tie"}:
            raise ValueError("preference must be A, B, or tie")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")


@dataclass(frozen=True)
class BlindAdjudicationResult:
    scientistos_scores: tuple[float, ...]
    baseline_scores: tuple[float, ...]
    packets: int
    judges: int
    ties: int
    agreement: float


def prepare_blind_pairs(
    scientistos_artifacts: Mapping[str, str | Path],
    baseline_artifacts: Mapping[str, str | Path],
    *,
    output_dir: str | Path,
    seed: int,
) -> tuple[tuple[BlindPair, ...], tuple[BlindKey, ...]]:
    """Copy aligned artifacts to anonymous A/B packets and return a private unblinding key.

    Artifact filenames and source directories are never exposed in the public packet manifest.
    The private key must be retained outside the judge-visible directory.
    """
    if set(scientistos_artifacts) != set(baseline_artifacts):
        raise ValueError("ScientistOS and baseline artifacts must have identical item IDs")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    public = root / "blind_packets"
    public.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pairs: list[BlindPair] = []
    keys: list[BlindKey] = []
    for item_id in sorted(scientistos_artifacts):
        s = Path(scientistos_artifacts[item_id])
        b = Path(baseline_artifacts[item_id])
        if not s.is_file() or not b.is_file():
            raise FileNotFoundError(f"missing artifact for item {item_id}")
        sraw = s.read_bytes()
        braw = b.read_bytes()
        ssha = _sha(sraw)
        bsha = _sha(braw)
        packet_id = hashlib.sha256(f"{seed}:{item_id}:{ssha}:{bsha}".encode()).hexdigest()[:20]
        packet_dir = public / packet_id
        packet_dir.mkdir(exist_ok=True)
        s_label = "A" if rng.random() < 0.5 else "B"
        b_label = "B" if s_label == "A" else "A"
        # Preserve only the suffix required to open the artifact; labels carry no scaffold identity.
        s_out = packet_dir / f"{s_label}{s.suffix.lower()}"
        b_out = packet_dir / f"{b_label}{b.suffix.lower()}"
        s_out.write_bytes(sraw)
        b_out.write_bytes(braw)
        amap = {s_label: s_out, b_label: b_out}
        pair = BlindPair(
            item_id,
            packet_id,
            str(amap["A"]),
            str(amap["B"]),
            _sha(amap["A"].read_bytes()),
            _sha(amap["B"].read_bytes()),
        )
        pairs.append(pair)
        keys.append(BlindKey(packet_id, s_label, b_label, ssha, bsha))
    manifest = [p.__dict__ for p in pairs]
    (public / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8"
    )
    return tuple(pairs), tuple(keys)


def adjudicate_blind_votes(
    pairs: Sequence[BlindPair],
    keys: Sequence[BlindKey],
    votes: Iterable[JudgeVote],
    *,
    min_judges_per_packet: int = 2,
) -> BlindAdjudicationResult:
    if min_judges_per_packet < 1:
        raise ValueError("min_judges_per_packet must be positive")
    key_by = {k.packet_id: k for k in keys}
    pair_ids = {p.packet_id for p in pairs}
    if pair_ids != set(key_by):
        raise ValueError("blind keys do not match packet set")
    by_packet: dict[str, list[JudgeVote]] = {pid: [] for pid in pair_ids}
    judge_ids = set()
    for vote in votes:
        if vote.packet_id not in by_packet:
            raise ValueError(f"vote references unknown packet {vote.packet_id}")
        by_packet[vote.packet_id].append(vote)
        judge_ids.add(vote.judge_id)
    s_scores = []
    b_scores = []
    ties = 0
    agreement_rows = []
    for p in pairs:
        rows = by_packet[p.packet_id]
        if len({v.judge_id for v in rows}) < min_judges_per_packet:
            raise ValueError(f"insufficient independent judges for packet {p.packet_id}")
        weighted = {"A": 0.0, "B": 0.0, "tie": 0.0}
        for v in rows:
            weighted[v.preference] += max(v.confidence, 1e-9)
        best = max(weighted.values())
        winners = [k for k, x in weighted.items() if abs(x - best) < 1e-12]
        verdict = winners[0] if len(winners) == 1 else "tie"
        if verdict == "tie":
            ties += 1
            s_scores.append(0.5)
            b_scores.append(0.5)
        else:
            scientistos_won = verdict == key_by[p.packet_id].scientistos_label
            s_scores.append(1.0 if scientistos_won else 0.0)
            b_scores.append(0.0 if scientistos_won else 1.0)
        # Agreement = fraction of votes matching the unweighted modal vote; ties count only exact ties.
        counts = {x: sum(v.preference == x for v in rows) for x in ("A", "B", "tie")}
        agreement_rows.append(max(counts.values()) / len(rows))
    return BlindAdjudicationResult(
        tuple(s_scores),
        tuple(b_scores),
        len(pairs),
        len(judge_ids),
        ties,
        sum(agreement_rows) / len(agreement_rows) if agreement_rows else 0.0,
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
