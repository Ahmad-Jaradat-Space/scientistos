from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TaskClass(StrEnum):
    IDEATION = "ideation"
    LITERATURE = "literature"
    CODING = "coding"
    ANALYSIS = "analysis"
    AUDIT = "audit"
    WRITING = "writing"
    VISION = "vision"


@dataclass(frozen=True)
class ModelRoute:
    name: str
    family: str
    task_classes: frozenset[TaskClass]
    cost_tier: int = 2
    judgment_capable: bool = True


class ModelRouter:
    """Capability routing without hard-coding vendor model names into scientific state."""

    def __init__(self, routes: list[ModelRoute]):
        self.routes = routes

    def choose(self, task: TaskClass, *, max_cost_tier: int = 3) -> ModelRoute:
        eligible = [
            r for r in self.routes if task in r.task_classes and r.cost_tier <= max_cost_tier
        ]
        if not eligible:
            raise LookupError(f"no model route available for {task}")
        return sorted(eligible, key=lambda r: (r.cost_tier, r.name))[0]

    @staticmethod
    def independent_judges(primary: ModelRoute, auditor: ModelRoute) -> bool:
        return primary.family.strip().casefold() != auditor.family.strip().casefold()
