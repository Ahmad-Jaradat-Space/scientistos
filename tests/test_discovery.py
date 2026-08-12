from scientistos.modules.discovery import (
    CriterionScore,
    HypothesisCandidate,
    evolve_discovery,
    rank_hypotheses,
)


class Evaluator:
    def score(self, candidate):
        x = 0.9 if "strong" in candidate.statement else 0.5
        return CriterionScore(x, x, x, x, x)


class Mutator:
    def mutate(self, candidate, n):
        return [
            HypothesisCandidate(
                f"{candidate.hypothesis_id}-{i}",
                candidate.statement + " strong",
                lineage=(candidate.hypothesis_id,),
            )
            for i in range(n)
        ]


def test_geometric_scoring_penalizes_weak_axis():
    balanced = CriterionScore(0.8, 0.8, 0.8, 0.8, 0.8)
    weak = CriterionScore(1, 1, 1, 0.01, 1)
    assert balanced.composite > weak.composite


def test_discovery_evolution_keeps_and_improves():
    seed = HypothesisCandidate("h1", "initial")
    rounds = evolve_discovery(
        [seed], Evaluator(), Mutator(), rounds=2, survivors=2, children_per_survivor=2
    )
    assert len(rounds) == 3
    assert "strong" in rounds[-1].entries[0].candidate.statement
    direct = rank_hypotheses([seed, HypothesisCandidate("h2", "strong")], Evaluator())
    assert direct.entries[0].candidate.hypothesis_id == "h2"
