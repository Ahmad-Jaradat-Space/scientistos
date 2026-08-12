from scientistos.modules.novelty import PriorArtCandidate, PriorArtRelation, assess_novelty


def test_exact_prior_art_blocks_novelty():
    candidates = [PriorArtCandidate("p1", PriorArtRelation.EXACT, 0.95, "same", True)]
    a = assess_novelty(candidates, search_coverage=0.9)
    assert a.exact_precedent_found
    assert a.score == 0.0


def test_coverage_caps_novelty():
    a = assess_novelty([], search_coverage=0.4)
    assert a.score <= 0.4
