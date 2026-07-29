"""Phase-0 attention auditing utilities for Qwen3-TTS."""

from .aci_metrics import (
    HeadMetrics,
    aci_alignment_cost,
    aci_dp_path,
    aci_entropy_cost,
    structural_metrics,
    structural_metrics_from_trace,
)
from .boundaries import SequenceBoundaries, non_streaming_icl_boundaries

__all__ = [
    "HeadMetrics",
    "SequenceBoundaries",
    "aci_alignment_cost",
    "aci_dp_path",
    "aci_entropy_cost",
    "non_streaming_icl_boundaries",
    "structural_metrics",
    "structural_metrics_from_trace",
]
