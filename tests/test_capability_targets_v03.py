from scientistos.evals.capabilities import TARGETS, release_readiness


def test_all_nine_competitive_targets_are_explicit():
    assert len(TARGETS) == 9
    assert {x.capability for x in TARGETS} == {
        "experiment_search",
        "literature_retrieval",
        "multimodal_rag",
        "statistical_breadth",
        "causal_inference",
        "manuscript_generation",
        "peer_review",
        "figure_generation",
        "autonomous_discovery",
    }
    ok, missing = release_readiness({x.capability: True for x in TARGETS})
    assert ok and not missing
