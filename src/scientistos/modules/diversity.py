from __future__ import annotations

from dataclasses import dataclass

from .evidence import lexical_overlap


@dataclass(frozen=True)
class DiverseItem:
    item_id: str
    text: str
    quality: float


def select_diverse(
    items: list[DiverseItem],
    *,
    keep: int,
    max_similarity: float = 0.72,
) -> list[DiverseItem]:
    """Greedy quality-first selection with a proximity ceiling to prevent hypothesis collapse."""
    if keep < 0 or not 0 <= max_similarity <= 1:
        raise ValueError("invalid diversity configuration")
    selected: list[DiverseItem] = []
    for item in sorted(items, key=lambda x: x.quality, reverse=True):
        if all(lexical_overlap(item.text, chosen.text) <= max_similarity for chosen in selected):
            selected.append(item)
            if len(selected) >= keep:
                break
    return selected
