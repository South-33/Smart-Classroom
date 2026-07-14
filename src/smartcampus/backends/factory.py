from __future__ import annotations

from .adaface_embedder import AdaFaceEmbedder
from .insightface_embedder import InsightFaceEmbedder
from .opencv_sface_embedder import OpenCvSFaceEmbedder
from ..config import AppConfig


def create_face_embedder(config: AppConfig, *, shared_embedding_source=None):
    if config.model.face_backend == "opencv_sface":
        return OpenCvSFaceEmbedder(
            detector_model=config.model.opencv_face_detector,
            recognizer_model=config.model.opencv_face_recognizer,
            face_config=config.face
        )
    if config.model.face_backend == "adaface":
        return AdaFaceEmbedder(
            det_size=config.model.face_det_size,
            providers=config.model.face_providers,
            model_path=config.model.adaface_model_path,
            face_config=config.face,
            shared_embedding_source=shared_embedding_source,
        )
    return InsightFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        face_config=config.face
    )
