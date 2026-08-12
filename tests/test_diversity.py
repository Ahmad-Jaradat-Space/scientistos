from scientistos.modules.diversity import DiverseItem, select_diverse


def test_diversity_prevents_near_duplicate_collapse():
    items = [
        DiverseItem("a", "source structure causes group delay bias", 0.9),
        DiverseItem("b", "source structure causes group delay bias in VGOS", 0.89),
        DiverseItem("c", "tropospheric gradients explain residual seasonality", 0.8),
    ]
    chosen = select_diverse(items, keep=2, max_similarity=0.6)
    assert [x.item_id for x in chosen] == ["a", "c"]
