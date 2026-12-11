"""Prospective residual-memory prototype; not the historical PDE forecaster.

Use EpisodicResidualMemoryV2 for forward-only chronological streams.
EpisodicResidualMemory remains available for the historical comparison.
"""

from .causal_memory_v2 import EpisodicResidualMemoryV2
from .memory import Correction, EpisodicResidualMemory

__all__ = ["Correction", "EpisodicResidualMemory", "EpisodicResidualMemoryV2"]
