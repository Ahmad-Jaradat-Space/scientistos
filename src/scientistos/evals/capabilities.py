from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapabilityTarget:
    capability: str
    baselines: tuple[str, ...]
    benchmarks: tuple[str, ...]
    primary_metrics: tuple[str, ...]
    release_gate: str


TARGETS: tuple[CapabilityTarget, ...] = (
    CapabilityTarget(
        "experiment_search",
        ("AI Scientist-v2", "ERA/ResearchGym"),
        ("researchgym", "scienceagentbench", "airs_bench"),
        ("objective improvement", "valid run rate", "cost", "replication rate"),
        "beat strongest baseline on primary score without worse validity/reproduction",
    ),
    CapabilityTarget(
        "literature_retrieval",
        ("PaperQA2", "AutoResearchBench baselines"),
        ("autoresearchbench", "astabench_literature"),
        ("Recall@k", "wide IoU", "deep accuracy", "citation precision", "cost"),
        "non-inferior retrieval accuracy with lower hallucination; superiority on at least one primary retrieval metric",
    ),
    CapabilityTarget(
        "multimodal_rag",
        ("PaperQA2 multimodal", "document MRAG baselines"),
        ("chart_mrag", "unidoc_bench", "papermind"),
        (
            "retrieval recall",
            "answer correctness",
            "coverage",
            "visual evidence use",
            "citation precision",
        ),
        "beat text-only and joint-embedding baselines; match/beat strongest fusion baseline",
    ),
    CapabilityTarget(
        "statistical_breadth",
        ("Open Scholar", "expert scripted analyses"),
        ("astabench_analysis", "seeded_statistics"),
        (
            "method selection accuracy",
            "numeric correctness",
            "assumption recall",
            "false-positive rate",
        ),
        "expert-adjudicated non-inferiority plus zero silent numeric fabrication",
    ),
    CapabilityTarget(
        "causal_inference",
        ("Open Scholar", "causal-agent baselines"),
        ("causalgame", "seeded_causal"),
        ("causal survival", "bias detection", "identification correctness", "assumption recall"),
        "beat strongest public agent baseline and pass seeded confounding/selection/measurement-error suite",
    ),
    CapabilityTarget(
        "manuscript_generation",
        ("PaperOrchestra", "ARS"),
        ("paperwritingbench",),
        (
            "overall quality",
            "literature quality",
            "claim faithfulness",
            "numeric fidelity",
            "citation faithfulness",
        ),
        "beat writing baseline while maintaining zero unsupported-claim regressions",
    ),
    CapabilityTarget(
        "peer_review",
        ("ARS", "ScholarPeer/Reviewer3-style systems"),
        ("reviewbench",),
        (
            "consequential issue recall",
            "false-positive rate",
            "claim alignment",
            "severity calibration",
        ),
        "higher consequential-issue recall at matched false-positive budget",
    ),
    CapabilityTarget(
        "figure_generation",
        ("PaperBanana", "PaperVizAgent/Crafter"),
        ("paperbanana_bench", "fepbench"),
        ("faithfulness", "data fidelity", "readability", "editability", "accessibility"),
        "match/beat specialist generator on faithfulness while guaranteeing data/code provenance for quantitative figures",
    ),
    CapabilityTarget(
        "autonomous_discovery",
        ("Robin", "AI Scientist-v2"),
        ("researchclawbench", "researchgym", "sciagentarena"),
        (
            "rediscovery score",
            "valid evidence rate",
            "protocol match",
            "novelty precision",
            "reproduction",
            "cost",
        ),
        "beat strongest baseline under same model/tool/budget and independent expert adjudication",
    ),
)


def target_map() -> dict[str, CapabilityTarget]:
    return {x.capability: x for x in TARGETS}


def release_readiness(measurements: dict[str, bool]) -> tuple[bool, tuple[str, ...]]:
    missing = tuple(x.capability for x in TARGETS if not measurements.get(x.capability, False))
    return not missing, missing
