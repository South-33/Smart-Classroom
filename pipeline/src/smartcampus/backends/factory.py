from __future__ import annotations

from .adaface_embedder import AdaFaceEmbedder
from ..config import AppConfig


def create_face_embedder(config: AppConfig, *, shared_embedding_source=None):
    if config.model.face_backend != "adaface":
        raise ValueError("The production face backend must be 'adaface'")
    return AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        engine_path=config.model.adaface_engine_path,
        face_config=config.face,
        shared_embedding_source=shared_embedding_source,
    )
