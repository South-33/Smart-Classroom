from __future__ import annotations

import numpy as np

from smartcampus.backends import ADAFACE_BACKEND_ID, INSIGHTFACE_BACKEND_ID, OPENCV_SFACE_BACKEND_ID, backend_id_for_name
from smartcampus.backends.adaface_embedder import _ALIGNMENT_OUTPUT_CENTER, _ARCFACE_REFERENCE_POINTS, _alignment_reference_points_with_padding
from smartcampus.backends import factory
from smartcampus.config import AppConfig, CameraConfig, DoorwayConfig, FaceConfig, ModelConfig


def make_config(face_backend: str) -> AppConfig:
    return AppConfig(
        model=ModelConfig(face_backend=face_backend, adaface_model_path="data/models/adaface_ir101_ms1mv2.pt"),
        doorway=DoorwayConfig(),
        face=FaceConfig(),
        camera=CameraConfig()
    )


def test_backend_id_for_name_supports_all_configured_backends() -> None:
    assert backend_id_for_name("insightface") == INSIGHTFACE_BACKEND_ID
    assert backend_id_for_name("adaface") == ADAFACE_BACKEND_ID
    assert backend_id_for_name("opencv_sface") == OPENCV_SFACE_BACKEND_ID


def test_create_face_embedder_selects_adaface(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class DummyAdaFace:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(factory, "AdaFaceEmbedder", DummyAdaFace)

    embedder = factory.create_face_embedder(make_config("adaface"))

    assert isinstance(embedder, DummyAdaFace)
    assert captured["model_path"] == "data/models/adaface_ir101_ms1mv2.pt"


def test_adaface_alignment_padding_keeps_template_centered() -> None:
    padded = _alignment_reference_points_with_padding(0.12)

    assert padded.shape == (5, 2)
    assert np.allclose(padded.mean(axis=0), _ARCFACE_REFERENCE_POINTS.mean(axis=0), atol=3.0)
    assert np.linalg.norm(padded[0] - _ALIGNMENT_OUTPUT_CENTER) < np.linalg.norm(_ARCFACE_REFERENCE_POINTS[0] - _ALIGNMENT_OUTPUT_CENTER)
