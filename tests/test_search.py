from scientistos.modules.search import EloItem, elo_update, evolutionary_search


class Generator:
    def mutate(self, candidate: int, n: int) -> list[int]:
        return [candidate + i + 1 for i in range(n)]


class Evaluator:
    def evaluate(self, candidate: int) -> float:
        return -abs(10 - candidate)


def test_objective_search_improves():
    out = evolutionary_search(
        [0], Generator(), Evaluator(), generations=4, children_per_parent=3, keep=3
    )
    assert out[0].score > -10


def test_elo_is_pairwise_not_absolute_truth():
    a, b = elo_update(EloItem("a"), EloItem("b"), 1.0)
    assert a.rating > 1000
    assert b.rating < 1000
    assert a.comparisons == b.comparisons == 1
