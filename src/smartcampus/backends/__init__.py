"""Stable embedding identifiers used by persisted enrollment registries."""
INSIGHTFACE_BACKEND_ID = "insightface-buffalo_l"
ADAFACE_BACKEND_ID = "adaface-scrfd-ir101-ms1mv2"


def backend_id_for_name(face_backend: str) -> str:
    if face_backend == "adaface":
        return ADAFACE_BACKEND_ID
    raise ValueError(f"Unsupported production face backend: {face_backend}")
