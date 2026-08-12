"""ScientistOS: evidence-first infrastructure for agent-assisted science."""

from .engine import ResearchEngine as ResearchEngine
from .models import EvidenceLevel as EvidenceLevel

__all__ = ["EvidenceLevel", "ResearchEngine"]
__version__ = "0.6.0"
