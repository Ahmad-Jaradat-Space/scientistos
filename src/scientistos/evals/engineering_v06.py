from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module

from scientistos.modules.methods_registry import METHODS


@dataclass(frozen=True)
class EngineeringCriterion:
    capability: str
    required_symbols: tuple[tuple[str, str], ...]
    required_methods: tuple[str, ...] = ()
    minimum_method_count: int = 0


@dataclass(frozen=True)
class EngineeringCell:
    capability: str
    ready: bool
    blockers: tuple[str, ...]


CRITERIA = (
    EngineeringCriterion(
        "experiment_search",
        (
            ("scientistos.modules.experiment_search_v05", "AdaptiveExperimentSearcher"),
            ("scientistos.modules.experiment_scheduler_v06", "AsyncHyperbandScheduler"),
            ("scientistos.modules.discovery_runtime_v06", "EventSourcedWorkQueue"),
        ),
    ),
    EngineeringCriterion(
        "literature_retrieval",
        (
            ("scientistos.modules.literature_v05", "DeepLiteratureSearcher"),
            ("scientistos.modules.retrieval_v06", "ReciprocalRankFusionRetriever"),
            ("scientistos.modules.literature_quality_v06", "cluster_versions"),
            ("scientistos.modules.fulltext_acquire_v05", "SafeFullTextAcquirer"),
        ),
    ),
    EngineeringCriterion(
        "multimodal_rag",
        (
            ("scientistos.modules.document_ingest_v05", "parse_pdf_multimodal"),
            ("scientistos.modules.universal_ingest_v06", "ingest_document"),
            ("scientistos.modules.agentic_rag_v06", "BudgetedAgenticRAG"),
            ("scientistos.modules.figure_quality_v06", "RenderedSemanticDiffAuditor"),
        ),
    ),
    EngineeringCriterion(
        "statistical_breadth",
        (
            ("scientistos.modules.statistics_depth_v06", "multinomial_logit"),
            ("scientistos.modules.specialized_stats_v05", "latent_class_binary"),
        ),
        minimum_method_count=80,
    ),
    EngineeringCriterion(
        "causal_inference",
        (
            ("scientistos.modules.causal_v05", "identify_causal_effect"),
            ("scientistos.modules.causal_sensitivity_v06", "rosenbaum_matched_pair_bounds"),
            ("scientistos.modules.heterogeneous_causal_v05", "orthogonal_cate_forest"),
        ),
        required_methods=(
            "tmle",
            "double_machine_learning",
            "staggered_group_time_did",
            "bartik_iv",
            "fuzzy_rd",
            "rosenbaum_bounds",
            "simex_measurement_error",
            "negative_control_battery",
        ),
    ),
    EngineeringCriterion(
        "manuscript_generation",
        (
            ("scientistos.modules.manuscript_v05", "EvidenceLockedPaperComposer"),
            ("scientistos.modules.manuscript_integrity_v06", "ManuscriptIntegrityAuditor"),
            ("scientistos.modules.submission_v05", "render_submission_bundle"),
        ),
    ),
    EngineeringCriterion(
        "peer_review",
        (
            ("scientistos.modules.review_v05", "PeerReviewOrchestrator"),
            ("scientistos.modules.review_calibration_v06", "reliability_adjusted_review"),
            ("scientistos.modules.review_v05", "RebuttalEvaluator"),
        ),
    ),
    EngineeringCriterion(
        "figure_generation",
        (
            ("scientistos.modules.reference_figures_v05", "ReferenceDrivenFigurePipeline"),
            ("scientistos.modules.figure_quality_v06", "quantitative_fidelity_check"),
            ("scientistos.providers.image_generation_v06", "CommandImageGenerator"),
        ),
    ),
    EngineeringCriterion(
        "autonomous_discovery",
        (
            ("scientistos.modules.discovery_director_v05", "AutonomousDiscoveryDirector"),
            ("scientistos.modules.discovery_runtime_v06", "EventSourcedWorkQueue"),
            ("scientistos.modules.discovery_v05", "expected_information_gain"),
        ),
    ),
)


def engineering_status() -> tuple[EngineeringCell, ...]:
    cells = []
    for c in CRITERIA:
        blockers = []
        for module, symbol in c.required_symbols:
            try:
                m = import_module(module)
                if not hasattr(m, symbol):
                    blockers.append(f"missing {module}:{symbol}")
            except Exception as e:
                blockers.append(f"cannot import {module}: {type(e).__name__}")
        for method in c.required_methods:
            if method not in METHODS:
                blockers.append(f"missing registered method: {method}")
        if c.minimum_method_count and len(METHODS) < c.minimum_method_count:
            blockers.append(f"method registry {len(METHODS)} < {c.minimum_method_count}")
        cells.append(EngineeringCell(c.capability, not blockers, tuple(blockers)))
    return tuple(cells)


def engineering_ready_mapping() -> Mapping[str, bool]:
    return {c.capability: c.ready for c in engineering_status()}
