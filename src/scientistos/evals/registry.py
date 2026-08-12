from __future__ import annotations

BENCHMARKS: dict[str, dict[str, str]] = {
    "papermind": {
        "purpose": "integrated multimodal reasoning and critique over scientific papers",
        "upstream": "PAPERMIND (ACL Findings 2026)",
    },
    "chart_mrag": {
        "purpose": "chart-centric multimodal retrieval augmented generation",
        "upstream": "Chart-MRAG Bench (ACL 2026)",
    },
    "unidoc_bench": {
        "purpose": "document-centric multimodal RAG over text, tables and figures",
        "upstream": "UniDoc-Bench (arXiv:2510.03663)",
    },
    "causalgame": {
        "purpose": "causal reasoning under confounding, selection bias and measurement error",
        "upstream": "CausalGame (arXiv:2607.04293)",
    },
    "reviewbench": {
        "purpose": "human-versus-AI manuscript review alignment and consequential critique",
        "upstream": "ReviewBench (2026)",
    },
    "lifescibench": {
        "purpose": "expert-grounded real-world life-science research reasoning",
        "upstream": "OpenAI LifeSciBench (2026)",
    },
    "astabench": {
        "purpose": "holistic scientific-agent evaluation across literature, code, data, and discovery",
        "upstream": "allenai/asta-bench",
    },
    "sciagentarena": {
        "purpose": "interactive real-world scientific challenges with stepwise verification",
        "upstream": "SciAgentArena (arXiv:2606.12736)",
    },
    "researchclawbench": {
        "purpose": "end-to-end scientific re-discovery across 40 tasks and 10 scientific domains",
        "upstream": "ResearchClawBench (arXiv:2606.07591)",
    },
    "scienceagentbench": {
        "purpose": "expert-validated data-driven scientific discovery tasks with executable programs",
        "upstream": "OSU-NLP-Group/ScienceAgentBench",
    },
    "researchgym": {
        "purpose": "open-ended AI research with objective baseline improvement under fixed budgets",
        "upstream": "Anikethh/ResearchGym",
    },
    "mle_bench": {
        "purpose": "machine-learning engineering under execution and resource constraints",
        "upstream": "openai/mle-bench",
    },
    "orbit_q": {
        "purpose": "scientific quantum programming with physical-fidelity and efficiency verification",
        "upstream": "ORBIT-Q (arXiv:2607.03105)",
    },
    "airs_bench": {
        "purpose": "frontier autonomous research tasks across the full research lifecycle",
        "upstream": "AIRS-Bench (arXiv:2602.06855)",
    },
    "autoresearchbench": {
        "purpose": "deep and wide autonomous scientific literature discovery",
        "upstream": "CherYou/AutoResearchBench",
    },
    "paperbench": {
        "purpose": "end-to-end replication of top-tier ML research",
        "upstream": "openai/PaperBench",
    },
    "core_bench": {
        "purpose": "computational reproducibility of published research",
        "upstream": "siegelz/core-bench",
    },
    "projectionbench": {
        "purpose": "hypothesis generation under progressive information disclosure",
        "upstream": "ProjectionBench (arXiv:2605.30284)",
    },
    "paperwritingbench": {
        "purpose": "scientific manuscript construction from raw research material",
        "upstream": "google-research/paper-orchestra",
    },
    "paperbanana_bench": {
        "purpose": "academic methodology illustration quality",
        "upstream": "dwzhu-pku/PaperBanana",
    },
    "craftbench": {
        "purpose": "editable scientific figure generation across types and input conditions",
        "upstream": "HaozheZhao/Crafter",
    },
    "cellbench": {
        "purpose": "agentic analysis planning and discovery on published single-cell studies",
        "upstream": "CellVoyager / CellBench",
    },
    "biomed_aqa": {
        "purpose": "tool-aware multi-step biomedical data analysis",
        "upstream": "BioMedAgent / BioMed-AQA",
    },
}

BENCHMARKS.update(
    {
        "praib": {
            "purpose": "behavioral specificity and atomic-weakness detection in AI peer review",
            "upstream": "PRAIB (arXiv:2605.29815)",
        },
        "sciagentgym": {
            "purpose": "multi-step scientific tool use over 1,780 domain tools",
            "upstream": "SciAgentGym/SciAgentBench (2026)",
        },
        "genebench_pro": {
            "purpose": "research-level judgment-heavy computational biology analysis",
            "upstream": "OpenAI GeneBench-Pro (2026)",
        },
        "innovatorbench": {
            "purpose": "long-horizon innovative LLM research with runnable artifacts",
            "upstream": "InnovatorBench (arXiv:2510.27598)",
        },
    }
)

# v0.5 victory-ledger aliases/subsuites. These names make each mission row explicit rather than
# overloading a broad benchmark name with hidden task selection.
BENCHMARKS.update(
    {
        "astabench_literature": {
            "purpose": "AstaBench literature-search/retrieval subset",
            "upstream": "allenai/asta-bench",
        },
        "astabench_analysis": {
            "purpose": "AstaBench statistical/data-analysis subset",
            "upstream": "allenai/asta-bench",
        },
        "seeded_statistics": {
            "purpose": "ScientistOS frozen seeded statistical-defect suite with expert-script gold outputs",
            "upstream": "ScientistOS held-out evaluation",
        },
        "seeded_causal": {
            "purpose": "ScientistOS frozen confounding/selection/measurement-error causal stress suite",
            "upstream": "ScientistOS held-out evaluation",
        },
        "fepbench": {
            "purpose": "scientific figure semantic/text/relation precision",
            "upstream": "FEPBench (2026)",
        },
    }
)
