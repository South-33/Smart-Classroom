"""Compatibility import for frozen V32 replay and benchmark tooling.

The live model implementation is shared under ``smartcampus.person``. Keep
this import seam only while historical V32 tools still need their old module
path; no PersonViT implementation or state lives in the passage package.
"""

from ..person.personvit_tensorrt import (
    PERSONVIT_MAX_BATCH,
    PERSONVIT_MODEL_SHA256,
    PERSONVIT_TENSORRT_SCHEMA,
    TensorRTPersonViT,
    engine_manifest_path,
    validate_engine_manifest,
)

__all__ = [
    "PERSONVIT_MAX_BATCH",
    "PERSONVIT_MODEL_SHA256",
    "PERSONVIT_TENSORRT_SCHEMA",
    "TensorRTPersonViT",
    "engine_manifest_path",
    "validate_engine_manifest",
]
