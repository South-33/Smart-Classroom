"""Backend implementations for the prototype stack."""
INSIGHTFACE_BACKEND_ID = "insightface-buffalo_l"
ADAFACE_BACKEND_ID = "adaface-scrfd-ir101-ms1mv2"
OPENCV_SFACE_BACKEND_ID = "opencv-yunet-sface"


def backend_id_for_name(face_backend: str) -> str:
    if face_backend == "adaface":
        return ADAFACE_BACKEND_ID
    if face_backend == "opencv_sface":
        return OPENCV_SFACE_BACKEND_ID
    if face_backend == "insightface":
        return INSIGHTFACE_BACKEND_ID
    raise ValueError(f"Unknown face backend: {face_backend}")
