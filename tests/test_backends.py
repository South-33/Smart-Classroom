from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import numpy as np
import torch

from smartcampus.backends import ADAFACE_BACKEND_ID, INSIGHTFACE_BACKEND_ID, OPENCV_SFACE_BACKEND_ID, backend_id_for_name
from smartcampus.backends.adaface_embedder import AdaFaceEmbedder, _ALIGNMENT_OUTPUT_CENTER, _ARCFACE_REFERENCE_POINTS, _alignment_reference_points_with_padding
from smartcampus.backends import factory
from smartcampus.backends import insightface_embedder
from smartcampus.backends.ultralytics_tracker import detector_imgsz_for_shape, warmup_tensorrt_detector
from smartcampus.backends.ultralytics_batched import common_detector_imgsz
from smartcampus.config import AppConfig, CameraConfig, DoorwayConfig, FaceConfig, ModelConfig
from smartcampus.utils import motion_anisotropy_score
from tools.export_antispoof_mn3 import _auto_detect_kprokofi_config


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


def test_create_face_embedder_forwards_shared_adaface_embedding_source(monkeypatch) -> None:
    captured: dict[str, object] = {}
    shared_source = object()

    class DummyAdaFace:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(factory, "AdaFaceEmbedder", DummyAdaFace)

    factory.create_face_embedder(make_config("adaface"), shared_embedding_source=shared_source)

    assert captured["shared_embedding_source"] is shared_source


def test_shared_adaface_source_reuses_detector_and_model() -> None:
    detector = object()
    model = object()
    detector_lock = threading.RLock()
    model_lock = threading.RLock()
    model_executor = object()
    source = SimpleNamespace(
        detector=detector,
        _detector_lock=detector_lock,
        model_path="shared.pt",
        model=model,
        _model_lock=model_lock,
        _model_executor=model_executor,
    )

    shared = AdaFaceEmbedder(
        det_size=(320, 320),
        providers=("CPUExecutionProvider",),
        model_path=None,
        face_config=FaceConfig(),
        shared_embedding_source=source,
    )

    assert shared.detector is detector
    assert shared._detector_lock is detector_lock
    assert shared.model is model
    assert shared._model_lock is model_lock
    assert shared._model_executor is model_executor


def test_adaface_forward_uses_one_persistent_model_thread() -> None:
    model_threads: set[int] = set()
    caller_threads: set[int] = set()

    class FakeModel:
        def __call__(self, batch):
            model_threads.add(threading.get_ident())
            count = batch.shape[0]
            return torch.ones((count, 2)), torch.ones((count, 1))

    embedder = object.__new__(AdaFaceEmbedder)
    embedder.device = torch.device("cpu")
    embedder.model = FakeModel()
    embedder._model_lock = threading.RLock()
    embedder._model_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AdaFaceTest")

    def invoke():
        caller_threads.add(threading.get_ident())
        return embedder._forward_model(torch.zeros((1, 3, 112, 112), dtype=torch.uint8))

    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            futures = [callers.submit(invoke), callers.submit(invoke)]
            results = [future.result() for future in futures]
    finally:
        embedder._model_executor.shutdown(wait=True)

    assert len(results) == 2
    assert len(model_threads) == 1
    assert model_threads.isdisjoint(caller_threads)


def test_standalone_adaface_close_shuts_down_its_executor() -> None:
    calls = []

    class FakeExecutor:
        def shutdown(self, **kwargs):
            calls.append(kwargs)

    embedder = object.__new__(AdaFaceEmbedder)
    embedder._owns_model = True
    embedder._model_executor = FakeExecutor()

    embedder.close()

    assert embedder._model_executor is None
    assert calls == [{"wait": True, "cancel_futures": True}]


def test_adaface_embedding_batch_limit_preserves_order(monkeypatch) -> None:
    embedder = object.__new__(AdaFaceEmbedder)
    embedder.max_embedding_batch_size = 2
    calls: list[list[int]] = []

    def encode_once(crops):
        values = [int(crop[0, 0, 0]) for crop in crops]
        calls.append(values)
        return [np.asarray([value], dtype=np.float32) for value in values], [float(value) for value in values]

    monkeypatch.setattr(embedder, "_encode_batch_once", encode_once)
    crops = [np.full((1, 1, 1), value, dtype=np.uint8) for value in range(5)]

    embeddings, norms = embedder._encode_batch(crops)

    assert calls == [[0, 1], [2, 3], [4]]
    assert [int(embedding[0]) for embedding in embeddings] == [0, 1, 2, 3, 4]
    assert norms == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_tensor_rt_face_provider_uses_fp32_engine_cache(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(insightface_embedder.os, "name", "posix")
    monkeypatch.setenv(insightface_embedder.TRT_CACHE_ENV, str(tmp_path))

    providers = insightface_embedder.resolve_face_providers(
        ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
    )

    provider_name, options = providers[0]
    assert provider_name == "TensorrtExecutionProvider"
    assert options["trt_engine_cache_enable"] is True
    assert options["trt_engine_cache_path"] == str(tmp_path)
    assert options["trt_timing_cache_enable"] is True
    assert options["trt_max_workspace_size"] == 256 * 1024 * 1024
    assert options["trt_auxiliary_streams"] == 0
    assert options["trt_context_memory_sharing_enable"] is True
    assert "trt_fp16_enable" not in options


def test_adaface_alignment_padding_keeps_template_centered() -> None:
    padded = _alignment_reference_points_with_padding(0.12)

    assert padded.shape == (5, 2)
    assert np.allclose(padded.mean(axis=0), _ARCFACE_REFERENCE_POINTS.mean(axis=0), atol=3.0)
    assert np.linalg.norm(padded[0] - _ALIGNMENT_OUTPUT_CENTER) < np.linalg.norm(_ARCFACE_REFERENCE_POINTS[0] - _ALIGNMENT_OUTPUT_CENTER)


def test_auto_detect_kprokofi_config_prefers_configs_directory(tmp_path) -> None:
    repo_root = tmp_path / "kprokofi"
    configs_dir = repo_root / "configs"
    configs_dir.mkdir(parents=True)
    preferred = configs_dir / "config.py"
    fallback = repo_root / "config.py"
    preferred.write_text("# preferred\n", encoding="utf-8")
    fallback.write_text("# fallback\n", encoding="utf-8")

    detected = _auto_detect_kprokofi_config(repo_root)

    assert detected == preferred


def test_detector_imgsz_for_shape_caps_longest_side_preserving_aspect_ratio() -> None:
    assert detector_imgsz_for_shape((1536, 2048, 3), 640) == (480, 640)
    assert detector_imgsz_for_shape((1080, 1920, 3), 960) == (544, 960)
    assert detector_imgsz_for_shape((944, 1280, 3), 960) == (736, 960)


def test_detector_imgsz_for_shape_does_not_upscale_small_frames() -> None:
    assert detector_imgsz_for_shape((480, 640, 3), 960) == (480, 640)


def test_common_detector_imgsz_uses_smallest_mixed_aspect_canvas() -> None:
    assert common_detector_imgsz([(608, 800), (448, 800)]) == (608, 800)
    assert common_detector_imgsz([(448, 800), (448, 800)]) == (448, 800)
    assert common_detector_imgsz([(608, 800), None]) is None


def test_tensorrt_detector_warmup_reserves_requested_batch_and_shape() -> None:
    calls: list[tuple[object, dict]] = []

    class FakeModel:
        def predict(self, source, **kwargs):
            calls.append((source, kwargs))

    warmup_tensorrt_detector(FakeModel(), "detector.engine", 800, batch_size=2)

    source, kwargs = calls[0]
    assert isinstance(source, list)
    assert len(source) == 2
    assert all(frame.shape == (800, 800, 3) for frame in source)
    assert kwargs == {"imgsz": 800, "verbose": False}


def test_tensorrt_detector_warmup_leaves_portable_models_lazy() -> None:
    class FakeModel:
        def predict(self, source, **kwargs):
            raise AssertionError("portable models should not be warmed during construction")

    warmup_tensorrt_detector(FakeModel(), "yolo26s.pt", 800)


def test_tensorrt_detector_warmup_explains_recovery() -> None:
    class BrokenModel:
        def predict(self, source, **kwargs):
            raise AttributeError("'NoneType' object has no attribute 'set_input_shape'")

    with np.testing.assert_raises_regex(RuntimeError, "rebuild the engine on this machine"):
        warmup_tensorrt_detector(BrokenModel(), "detector.engine", 800)


def test_motion_anisotropy_score_is_zero_for_flat_image() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    assert motion_anisotropy_score(image) == 0.0


def test_motion_anisotropy_score_detects_directional_structure() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, 30:34] = 255
    assert motion_anisotropy_score(image) > 0.9
