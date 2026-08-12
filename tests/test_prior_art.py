from scientistos.modules.novelty import PriorArtRelation
from scientistos.modules.prior_art import (
    ContributionClaim,
    ContributionFacet,
    PriorArtEdge,
    PriorArtGraph,
)


def test_prior_art_graph_penalizes_unsearched_facets():
    graph = PriorArtGraph(
        ContributionClaim(
            "new method on a new dataset", (ContributionFacet.METHOD, ContributionFacet.DATASET)
        )
    )
    graph.add(
        PriorArtEdge(
            "s1",
            PriorArtRelation.NEAR,
            (ContributionFacet.METHOD,),
            0.7,
            "dataset differs",
            True,
            "p.4",
        )
    )
    result = graph.assess(0.9)
    assert result["confidence"] <= 0.5
    assert ContributionFacet.DATASET in graph.missing_facets()


def test_exact_prior_art_collapses_novelty():
    graph = PriorArtGraph(ContributionClaim("same method", (ContributionFacet.METHOD,)))
    graph.add(
        PriorArtEdge("s1", PriorArtRelation.EXACT, (ContributionFacet.METHOD,), 0.95, "none", True)
    )
    result = graph.assess(1.0)
    assert result["exact_precedent_found"] is True
    assert result["score"] == 0.0
