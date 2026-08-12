from scientistos.modules.experiment_search import ObjectiveScore, ucb_tree_search


class Mutator:
    def mutate(self, x):
        return x + 1


class Evaluator:
    def evaluate(self, x):
        return ObjectiveScore(primary=float(x), validity=1.0, cost=0.0)


def test_ucb_tree_search_improves_scorable_candidate():
    result = ucb_tree_search(0, Mutator(), Evaluator(), iterations=8, exploration=0.5)
    assert result.best_candidate > 0
    assert result.best_score.primary == result.best_candidate
    assert len(result.nodes) == 9
