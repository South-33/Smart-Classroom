"""Stable embedding identifiers used by persisted enrollment registries."""
from pathlib import Path


INSIGHTFACE_BACKEND_ID = "insightface-buffalo_l"
# These are the CVLFace-exported checkpoints.  Their published model configs
# declare RGB input, so the color convention is part of the persisted matcher
# namespace.  The suffix prevents pre-correction BGR vectors from mixing with
# the corrected vectors after a deployment update.
ADAFACE_MS1MV2_BACKEND_ID = "adaface-scrfd-ir101-ms1mv2-rgb-v1"
ADAFACE_WEBFACE12M_BACKEND_ID = "adaface-scrfd-ir101-webface12m-rgb-v1"
LEGACY_ADAFACE_MS1MV2_BACKEND_ID = "adaface-scrfd-ir101-ms1mv2"
LEGACY_ADAFACE_WEBFACE12M_BACKEND_ID = "adaface-scrfd-ir101-webface12m"
# Compatibility name for callers and registries that explicitly mean MS1MV2.
ADAFACE_BACKEND_ID = ADAFACE_MS1MV2_BACKEND_ID


def adaface_backend_id_for_model(model_path: str | Path | None) -> str:
    """Return the persisted namespace for a known AdaFace IR101 checkpoint.

    Checkpoint variants share an architecture and output shape, but their vectors
    are not interchangeable.  The namespace is therefore intentionally derived
    from the selected weights instead of only from ``face_backend``.
    """
    name = "" if model_path is None else Path(model_path).name.lower()
    if not name or "ms1mv2" in name:
        return ADAFACE_MS1MV2_BACKEND_ID
    if "webface12m" in name:
        return ADAFACE_WEBFACE12M_BACKEND_ID
    raise ValueError(
        "Unsupported AdaFace checkpoint name. Expected a filename containing "
        "'ms1mv2' or 'webface12m'."
    )


def backend_id_for_name(face_backend: str, *, adaface_model_path: str | Path | None = None) -> str:
    if face_backend == "adaface":
        return adaface_backend_id_for_model(adaface_model_path)
    raise ValueError(f"Unsupported production face backend: {face_backend}")
