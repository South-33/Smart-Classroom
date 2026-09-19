"""Active camera-timing API for Passage synthetic training.

The measured timing model still lives in the legacy cache builder for backward
reproducibility.  Active code imports it only through this narrow compatibility
surface.  If timing behavior changes, migrate the implementation here first.
"""

from pipeline.validation.experiments.passage_research.synthetic_training_cache import (
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    apply_temporal_phase,
    camera_pair_source_skew_ms,
)

__all__ = [
    "DEFAULT_CAMERA_TIMING_PROFILE",
    "DEFAULT_TEMPORAL_PHASE_PROFILE",
    "apply_temporal_phase",
    "camera_pair_source_skew_ms",
]
