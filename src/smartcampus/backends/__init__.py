"""Backend implementations for the prototype stack."""
INSIGHTFACE_BACKEND_ID = "insightface-buffalo_l"
OPENCV_SFACE_BACKEND_ID = "opencv-yunet-sface"


def backend_id_for_name(face_backend: str) -> str:
    if face_backend == "opencv_sface":
        return OPENCV_SFACE_BACKEND_ID
    return INSIGHTFACE_BACKEND_ID
