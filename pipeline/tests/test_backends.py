from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from smartcampus.face.backend_ids import (
    ADAFACE_MS1MV2_BACKEND_ID,
    ADAFACE_WEBFACE12M_BACKEND_ID,
    LEGACY_ADAFACE_MS1MV2_BACKEND_ID,
    LEGACY_ADAFACE_WEBFACE12M_BACKEND_ID,
    adaface_backend_id_for_model,
    backend_id_for_name,
)
from smartcampus.face.adaface_embedder import (
    AdaFaceEmbedder,
    _ALIGNMENT_OUTPUT_CENTER,
    _ARCFACE_REFERENCE_POINTS,
    _alignment_reference_points_with_padding,
    _embedding_batch_limit,
    _prepare_adaface_input,
)
from smartcampus.runtime import backends as factory
from smartcampus.face.scrfd_batched import prepare_scrfd_batch
from smartcampus.face import scrfd_runtime
from smartcampus.person.ultralytics_tracker import (
    detector_imgsz_for_shape,
    detector_to_original_points,
    detector_to_original_xyxy,
    prepare_detector_frame,
    warmup_tensorrt_detector,
)
from smartcampus.person.ultralytics_batched import (
    UltralyticsBatchedByteTracker,
    common_detector_imgsz,
)
from smartcampus.config import AppConfig, CameraConfig, FaceConfig, ModelConfig


def make_config(face_backend: str) -> AppConfig:
    return AppConfig(
        model=ModelConfig(
            face_backend=face_backend,
            adaface_model_path="pipeline/src/smartcampus/face/models/adaface_ir101_ms1mv2.pt",
        ),
        face=FaceConfig(),
        camera=CameraConfig()
    )


def test_backend_id_for_name_supports_production_backend() -> None:
    assert backend_id_for_name("adaface") == ADAFACE_MS1MV2_BACKEND_ID


def test_adaface_checkpoint_variants_use_distinct_embedding_namespaces() -> None:
    assert (
        adaface_backend_id_for_model(
            "pipeline/src/smartcampus/face/models/adaface_ir101_ms1mv2.pt"
        )
        == ADAFACE_MS1MV2_BACKEND_ID
    )
    assert (
        adaface_backend_id_for_model(
            "pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt"
        )
        == ADAFACE_WEBFACE12M_BACKEND_ID
    )
    assert ADAFACE_MS1MV2_BACKEND_ID != LEGACY_ADAFACE_MS1MV2_BACKEND_ID
    assert ADAFACE_WEBFACE12M_BACKEND_ID != LEGACY_ADAFACE_WEBFACE12M_BACKEND_ID


def test_jetson_adaface_default_batch_limit_is_four(monkeypatch) -> None:
    monkeypatch.delenv("SMARTCAMPUS_ADAFACE_MAX_BATCH_SIZE", raising=False)
    monkeypatch.setattr("smartcampus.face.adaface_embedder.is_jetson", lambda: True)

    assert _embedding_batch_limit(torch.device("cuda")) == 4


def test_create_face_embedder_selects_adaface(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class DummyAdaFace:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(factory, "AdaFaceEmbedder", DummyAdaFace)
    monkeypatch.setattr(factory, "is_jetson", lambda: False)

    embedder = factory.create_face_embedder(make_config("adaface"))

    assert isinstance(embedder, DummyAdaFace)
    assert captured["model_path"] == "pipeline/src/smartcampus/face/models/adaface_ir101_ms1mv2.pt"
    assert captured["engine_path"] is None
    assert captured["require_tensorrt"] is False
    assert captured["detection_enabled"] is True


def test_create_face_embedder_can_skip_resident_face_detector(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class DummyAdaFace:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(factory, "AdaFaceEmbedder", DummyAdaFace)
    monkeypatch.setattr(factory, "is_jetson", lambda: False)

    factory.create_face_embedder(make_config("adaface"), with_detector=False)

    assert captured["detection_enabled"] is False


def test_create_face_embedder_requires_existing_tensorrt_engine_on_jetson(
    monkeypatch, tmp_path: Path
) -> None:
    config = make_config("adaface")
    config.model.adaface_engine_path = str(tmp_path / "missing.engine")
    monkeypatch.setattr(factory, "is_jetson", lambda: True)

    with pytest.raises(RuntimeError, match="requires its TensorRT engine"):
        factory.create_face_embedder(config)


def test_create_face_embedder_requires_tensorrt_runner_on_jetson(
    monkeypatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}
    engine = tmp_path / "adaface.engine"
    engine.write_bytes(b"engine")
    config = make_config("adaface")
    config.model.adaface_engine_path = str(engine)

    class DummyAdaFace:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(factory, "AdaFaceEmbedder", DummyAdaFace)
    monkeypatch.setattr(factory, "is_jetson", lambda: True)

    factory.create_face_embedder(config)

    assert captured["engine_path"] == str(engine)
    assert captured["require_tensorrt"] is True


def test_create_face_embedder_forwards_shared_adaface_embedding_source(monkeypatch) -> None:
    captured: dict[str, object] = {}
    shared_source = object()

    class DummyAdaFace:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(factory, "AdaFaceEmbedder", DummyAdaFace)
    monkeypatch.setattr(factory, "is_jetson", lambda: False)

    factory.create_face_embedder(make_config("adaface"), shared_embedding_source=shared_source)

    assert captured["shared_embedding_source"] is shared_source


def test_adaface_required_tensorrt_failure_never_loads_pytorch(
    monkeypatch, tmp_path: Path
) -> None:
    import smartcampus.face.adaface_embedder as module

    class DummyDetector:
        def __init__(self, *_args, **_kwargs) -> None:
            self.models = {}

        def get(self, _frame):
            return []

    class FailingRunner:
        def __init__(self, *_args, **_kwargs) -> None:
            raise RuntimeError("bad TensorRT engine")

    monkeypatch.setattr(module, "is_jetson", lambda: True)
    monkeypatch.setattr(module, "verified_scrfd_batch_model", lambda: "scrfd.onnx")
    monkeypatch.setattr(module, "configured_scrfd_batch_limit", lambda: 1)
    monkeypatch.setattr(module, "BatchedScrfdDetector", DummyDetector)
    monkeypatch.setattr(AdaFaceEmbedder, "_warm_up_face_detector", lambda *_args: None)
    monkeypatch.setattr(
        AdaFaceEmbedder,
        "_ensure_model_file",
        lambda _self, _path: tmp_path / "adaface_ir101_webface12m.pt",
    )

    def fail_pytorch(*_args, **_kwargs):
        pytest.fail("required TensorRT failure must not load the PyTorch model")

    monkeypatch.setattr(AdaFaceEmbedder, "_load_model", fail_pytorch)
    monkeypatch.setitem(
        sys.modules,
        "smartcampus.face.adaface_tensorrt",
        SimpleNamespace(TensorRTAdaFaceRunner=FailingRunner),
    )

    with pytest.raises(RuntimeError, match="TensorRT is required"):
        AdaFaceEmbedder(
            det_size=(320, 320),
            providers=("CUDAExecutionProvider",),
            model_path="adaface.pt",
            face_config=FaceConfig(),
            engine_path=str(tmp_path / "adaface.engine"),
            require_tensorrt=True,
        )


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
        backend_id=ADAFACE_MS1MV2_BACKEND_ID,
        model=model,
        _model_lock=model_lock,
        _model_executor=model_executor,
        batch_seconds={1: .008, 4: .015},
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
    assert shared.batch_seconds is source.batch_seconds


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


def test_adaface_input_converts_capture_bgr_to_cvlface_rgb() -> None:
    captured: list[torch.Tensor] = []

    class FakeModel:
        def __call__(self, batch):
            captured.append(batch.detach().clone())
            count = batch.shape[0]
            return torch.ones((count, 2)), torch.ones((count, 1))

    embedder = object.__new__(AdaFaceEmbedder)
    embedder.device = torch.device("cpu")
    embedder.model = FakeModel()
    embedder._model_lock = threading.RLock()
    embedder._model_executor = None

    capture_batch = torch.zeros((1, 3, 112, 112), dtype=torch.uint8)
    capture_batch[:, 0] = 10
    capture_batch[:, 1] = 20
    capture_batch[:, 2] = 30
    embedder._forward_model(capture_batch)

    assert len(captured) == 1
    expected = torch.tensor(
        [((30 / 255.0) - 0.5) / 0.5, ((20 / 255.0) - 0.5) / 0.5, ((10 / 255.0) - 0.5) / 0.5]
    )
    assert torch.allclose(captured[0][0, :, 0, 0], expected)


def test_adaface_input_is_contiguous_after_channel_reorder() -> None:
    capture_batch = torch.zeros((2, 3, 112, 112), dtype=torch.uint8)
    prepared = _prepare_adaface_input(capture_batch)
    assert prepared.is_contiguous()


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


def test_adaface_cuda_warmup_reserves_single_and_max_batch_shapes(monkeypatch) -> None:
    embedder = object.__new__(AdaFaceEmbedder)
    embedder.batch_seconds = {}
    embedder.max_embedding_batch_size = 4
    warmed_shapes: list[tuple[int, ...]] = []

    monkeypatch.setattr(
        embedder,
        "_forward_model",
        lambda batch: warmed_shapes.append(tuple(batch.shape)),
    )

    embedder._warm_up_cuda_model()

    assert sorted(set(warmed_shapes)) == [
        (1, 3, 112, 112),
        (2, 3, 112, 112),
        (3, 3, 112, 112),
        (4, 3, 112, 112),
    ]
    assert set(embedder.batch_seconds) == {1, 2, 3, 4}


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


def test_tensor_rt_face_provider_uses_fp16_engine_cache(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(scrfd_runtime.os, "name", "posix")
    monkeypatch.setenv(scrfd_runtime.TRT_CACHE_ENV, str(tmp_path))

    providers = scrfd_runtime.resolve_face_providers(
        ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
    )

    provider_name, options = providers[0]
    assert provider_name == "TensorrtExecutionProvider"
    assert options["trt_engine_cache_enable"] is True
    assert options["trt_engine_cache_path"] == str(tmp_path)
    assert options["trt_timing_cache_enable"] is True
    assert options["trt_fp16_enable"] is True
    assert options["trt_max_workspace_size"] == 256 * 1024 * 1024
    assert options["trt_auxiliary_streams"] == 0
    assert options["trt_context_memory_sharing_enable"] is True
    assert options["trt_engine_cache_prefix"] == "smartcampus_scrfd_fp16_mem256_v1"


def test_tensor_rt_face_provider_sets_dynamic_scrfd_profile(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(scrfd_runtime.os, "name", "posix")
    monkeypatch.setenv(scrfd_runtime.TRT_CACHE_ENV, str(tmp_path))

    providers = scrfd_runtime.resolve_face_providers(
        ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
        scrfd_profile_max_batch=4,
    )

    _provider_name, options = providers[0]
    assert options["trt_profile_min_shapes"] == "input.1:1x3x320x320"
    assert options["trt_profile_opt_shapes"] == "input.1:4x3x320x320"
    assert options["trt_profile_max_shapes"] == "input.1:4x3x320x320"
    assert options["trt_engine_cache_prefix"].endswith("_batch4")


def test_prepare_scrfd_batch_preserves_batch_and_aspect_ratio() -> None:
    frames = [
        np.full((180, 320, 3), 40, dtype=np.uint8),
        np.full((320, 180, 3), 90, dtype=np.uint8),
    ]

    prepared = prepare_scrfd_batch(frames)

    assert prepared.blob.shape == (2, 3, 320, 320)
    assert prepared.blob.dtype == np.float32
    assert prepared.scales == (1.0, 1.0)


def test_adaface_alignment_padding_keeps_template_centered() -> None:
    padded = _alignment_reference_points_with_padding(0.12)

    assert padded.shape == (5, 2)
    assert np.allclose(padded.mean(axis=0), _ARCFACE_REFERENCE_POINTS.mean(axis=0), atol=3.0)
    assert np.linalg.norm(padded[0] - _ALIGNMENT_OUTPUT_CENTER) < np.linalg.norm(_ARCFACE_REFERENCE_POINTS[0] - _ALIGNMENT_OUTPUT_CENTER)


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


@pytest.mark.parametrize("shape,max_side", [
    ((1080, 1920, 3), 608), ((1080, 1920, 3), 640),
    ((1920, 1080, 3), 640), ((721, 1281, 3), 640),
    ((1001, 1001, 3), 640), ((480, 640, 3), 640),
])
def test_prepared_detector_frame_matches_ultralytics_letterbox(shape, max_side) -> None:
    from ultralytics.data.augment import LetterBox

    frame = np.random.default_rng(71).integers(0, 256, shape, dtype=np.uint8)
    prepared = prepare_detector_frame(frame, max_side)
    target = detector_imgsz_for_shape(shape, max_side)
    expected = LetterBox(new_shape=target, auto=False, stride=32)(image=frame)

    assert prepared.shape == (*target, 3)
    assert prepared.flags.c_contiguous
    assert np.array_equal(prepared, expected)
    retained = prepared.copy()
    prepare_detector_frame(np.zeros_like(frame), max_side)
    assert np.array_equal(prepared, retained)


def test_detector_coordinate_restore_undoes_centered_letterbox() -> None:
    bbox = detector_to_original_xyxy((0.0, 5.0, 608.0, 347.0), (352, 608), (1080, 1920))
    points = detector_to_original_points(
        np.asarray([[[0.0, 5.0, 0.9], [608.0, 347.0, 0.8]]], dtype=np.float32),
        (352, 608),
        (1080, 1920),
    )

    assert np.allclose(bbox, (0.0, 0.0, 1920.0, 1080.0))
    assert np.allclose(points[0, :, :2], ((0.0, 0.0), (1920.0, 1080.0)))
    assert np.allclose(points[0, :, 2], (0.9, 0.8))


def test_empty_bytetrack_update_is_needed_only_with_live_tracker_state() -> None:
    empty = SimpleNamespace(tracked_stracks=[], lost_stracks=[])
    tracked = SimpleNamespace(tracked_stracks=[object()], lost_stracks=[])
    lost = SimpleNamespace(tracked_stracks=[], lost_stracks=[object()])

    assert not UltralyticsBatchedByteTracker._tracker_has_live_state(empty)
    assert UltralyticsBatchedByteTracker._tracker_has_live_state(tracked)
    assert UltralyticsBatchedByteTracker._tracker_has_live_state(lost)


def test_empty_scene_skips_bytetrack_update_and_cpu_box_transfer() -> None:
    class EmptyBoxes:
        def __len__(self):
            return 0

        def cpu(self):
            raise AssertionError("empty boxes should not be copied to CPU")

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [SimpleNamespace(boxes=EmptyBoxes(), names={0: "person"})]

    class EmptyTracker:
        tracked_stracks = []
        lost_stracks = []

        def update(self, _boxes, *, img):
            raise AssertionError("stateless empty tracker should not be updated")

    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.model = FakeModel()
    backend.trackers = [EmptyTracker()]
    backend.confidence = 0.25
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_tracking_ms = 0.0

    results = backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])

    assert results[0].person_tracks == []
    assert backend.last_tracking_ms >= 0.0


def test_active_bytetrack_receives_numpy_boxes_and_reports_per_stream_load() -> None:
    class OneBox:
        def __len__(self):
            return 1

        def cpu(self):
            return self

        def numpy(self):
            return "numpy-boxes"

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [
                SimpleNamespace(
                    boxes=OneBox(),
                    keypoints=None,
                    names={0: "person"},
                    speed={
                        "preprocess": 1.0,
                        "inference": 2.0,
                        "postprocess": 3.0,
                    },
                )
            ]

    class FakeTracker:
        tracked_stracks = []
        lost_stracks = []

        def update(self, boxes, *, img):
            assert boxes == "numpy-boxes"
            assert img is None
            return np.empty((0, 7), dtype=np.float32)

    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.task = "detect"
    backend.model = FakeModel()
    backend.trackers = [FakeTracker()]
    backend.confidence = 0.25
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()
    backend.forensic_trace_enabled = True

    results = backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])

    assert results[0].person_tracks == []
    assert backend.last_detection_counts == (1,)
    assert backend.last_tracker_state_counts == ((0, 0),)
    assert backend.last_predict_breakdown_ms == {
        "preprocess": 1.0,
        "inference": 2.0,
        "postprocess": 3.0,
    }
    assert len(backend.last_tracking_ms_by_stream) == 1
    assert backend.last_tracking_ms_by_stream[0] >= 0.0


def test_stateless_fasttrack_skips_detections_that_cannot_start_a_track() -> None:
    class NumericBoxes:
        def __init__(self) -> None:
            self.data = np.asarray(
                [[1.0, 2.0, 20.0, 30.0, 0.20, 0.0]],
                dtype=np.float32,
            )

        def __len__(self):
            return 1

        def cpu(self):
            return self

        def numpy(self):
            return self

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [
                SimpleNamespace(
                    boxes=NumericBoxes(),
                    keypoints=None,
                    names={0: "person"},
                    speed={},
                )
            ]

    class EmptyFastTracker:
        tracked_stracks = []
        lost_stracks = []
        frame_id = 7
        args = SimpleNamespace(new_track_thresh=0.30)

        def update(self, _boxes, *, img):
            raise AssertionError("sub-threshold stateless update should be skipped")

    tracker = EmptyFastTracker()
    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.task = "detect"
    backend.tracker_type = "fasttrack"
    backend.model = FakeModel()
    backend.trackers = [tracker]
    backend.confidence = 0.18
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()

    results = backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])

    assert results[0].person_tracks == []
    assert tracker.frame_id == 8
    assert backend.last_detection_counts == (1,)
    assert backend.last_tracking_ms_by_stream == (0.0,)

    tracker.tracked_stracks = [SimpleNamespace(track_id=1, is_activated=True)]
    updates: list[object] = []
    tracker.update = lambda boxes, *, img: updates.append(boxes) or np.empty(  # type: ignore[method-assign]
        (0, 7), dtype=np.float32
    )

    backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])

    assert len(updates) == 1


def test_prepared_detector_frames_restore_tracks_to_original_pixels() -> None:
    class NumericBoxes:
        def __init__(self) -> None:
            self.data = np.asarray([[0.0, 5.0, 608.0, 347.0, 0.9, 0.0]], dtype=np.float32)

        def __len__(self):
            return 1

        def cpu(self):
            return self

        def numpy(self):
            return self

    class FakeModel:
        def predict(self, frames, **kwargs):
            assert frames[0].shape == (352, 608, 3)
            assert kwargs["imgsz"] == (352, 608)
            return [
                SimpleNamespace(
                    boxes=NumericBoxes(),
                    keypoints=None,
                    names={0: "person"},
                    speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0},
                )
            ]

    class FakeTracker:
        tracked_stracks = []
        lost_stracks = []

        def update(self, boxes, *, img):
            assert isinstance(boxes, NumericBoxes)
            assert img is None
            return np.asarray([[0.0, 5.0, 608.0, 347.0, 1.0, 0.9, 0.0]], dtype=np.float32)

    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.task = "detect"
    backend.tracker_type = "bytetrack"
    backend.model = FakeModel()
    backend.trackers = [FakeTracker()]
    backend.confidence = 0.25
    backend.detector_max_side = 608
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()
    backend.forensic_trace_enabled = True

    raw = np.zeros((1080, 1920, 3), dtype=np.uint8)
    prepared = prepare_detector_frame(raw, 608)
    result = backend.track_frames([raw], detector_frames=[prepared])[0]

    assert result.person_tracks[0].bbox == (0, 0, 1920, 1080)
    assert np.allclose(backend.last_detection_records[0][0][:4], (0.0, 0.0, 1920.0, 1080.0))
    backend.forensic_trace_enabled = False
    recorded = backend.track_frames([raw], detector_frames=[prepared])[0]
    assert backend.last_detection_records == ([],)
    assert recorded.detection_rows is not None
    assert recorded.detection_rows.shape == (1, 6)
    assert recorded.detection_frame_shape == prepared.shape[:2]


def test_fasttrack_does_not_receive_image_pixels() -> None:
    class OneBox:
        def __len__(self):
            return 1

        def cpu(self):
            return self

        def numpy(self):
            return self

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [
                SimpleNamespace(
                    boxes=OneBox(),
                    keypoints=None,
                    names={0: "person"},
                    speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0},
                )
            ]

    class FakeTracker:
        tracked_stracks = [SimpleNamespace(track_id=1, is_activated=True)]
        lost_stracks = []

        def update(self, _boxes, *, img):
            assert img is None
            return np.empty((0, 7), dtype=np.float32)

    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.task = "detect"
    backend.tracker_type = "fasttrack"
    backend.model = FakeModel()
    backend.trackers = [FakeTracker()]
    backend.confidence = 0.25
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()

    backend.track_frames([np.zeros((32, 32, 3), dtype=np.uint8)])


def test_botsort_receives_the_frame_and_dropout_withholds_boxes() -> None:
    class OneBox:
        def __len__(self):
            return 1

        def __getitem__(self, _item):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self

    class FakeModel:
        def predict(self, _frames, **_kwargs):
            return [
                SimpleNamespace(
                    boxes=OneBox(),
                    keypoints=None,
                    names={0: "person"},
                    speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0},
                )
            ]

    class FakeTracker:
        tracked_stracks = [SimpleNamespace(track_id=1, is_activated=True)]
        lost_stracks = []

        def update(self, boxes, *, img):
            assert isinstance(boxes, OneBox)
            assert img is not None
            return np.empty((0, 7), dtype=np.float32)

    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.task = "detect"
    backend.tracker_type = "botsort"
    backend.model = FakeModel()
    backend.trackers = [FakeTracker()]
    backend.confidence = 0.25
    backend.detector_max_side = None
    backend.detector_iou = None
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}
    backend.last_pose_decode_ms = 0.0
    backend.last_tracking_ms = 0.0
    backend.last_tracking_ms_by_stream = ()
    backend.last_detection_counts = ()
    backend.last_tracker_state_counts = ()

    results = backend.track_frames(
        [np.zeros((32, 32, 3), dtype=np.uint8)],
        suppress_detections=True,
    )

    assert results[0].person_tracks == []
    assert backend.last_detection_counts == (0,)


def test_prepared_end2end_input_reuses_buffers_and_preserves_rgb_normalization() -> None:
    backend = object.__new__(UltralyticsBatchedByteTracker)
    first_frames = [
        np.full((32, 32, 3), [10, 20, 30], dtype=np.uint8),
        np.full((32, 32, 3), [40, 50, 60], dtype=np.uint8),
    ]

    first = backend._prepared_end2end_input(
        first_frames,
        device=torch.device("cpu"),
        fp16=False,
    )
    first_ptr = first.data_ptr()

    assert first.shape == (2, 3, 32, 32)
    assert first.dtype == torch.float32
    assert torch.allclose(first[0, :, 0, 0], torch.tensor([30, 20, 10]) / 255.0)
    assert torch.allclose(first[1, :, 0, 0], torch.tensor([60, 50, 40]) / 255.0)

    second = backend._prepared_end2end_input(
        [np.full((32, 32, 3), 255, dtype=np.uint8) for _ in range(2)],
        device=torch.device("cpu"),
        fp16=False,
    )

    assert second.data_ptr() == first_ptr
    assert torch.all(second == 1.0)


def test_prepared_end2end_detect_fast_path_filters_to_person_boxes_on_cpu() -> None:
    class FakeBackend:
        end2end = True
        fp16 = False

    class FakePredictor:
        model = FakeBackend()
        device = torch.device("cpu")

        def inference(self, image_tensor):
            assert image_tensor.shape == (2, 3, 32, 32)
            assert image_tensor.dtype == torch.float32
            return torch.tensor(
                [
                    [
                        [1.0, 2.0, 10.0, 12.0, 0.90, 0.0],
                        [3.0, 4.0, 11.0, 13.0, 0.80, 2.0],
                        [5.0, 6.0, 12.0, 14.0, 0.10, 0.0],
                    ],
                    [
                        [7.0, 8.0, 15.0, 18.0, 0.70, 0.0],
                        [1.0, 1.0, 2.0, 2.0, 0.20, 0.0],
                        [2.0, 2.0, 3.0, 3.0, 0.95, 4.0],
                    ],
                ],
                dtype=torch.float32,
            )

    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.task = "detect"
    backend.model = SimpleNamespace(predictor=FakePredictor())
    backend.confidence = 0.25
    backend.last_predict_ms = 0.0
    backend.last_predict_breakdown_ms = {}

    results = backend._predict_prepared_end2end(
        [
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.zeros((32, 32, 3), dtype=np.uint8),
        ]
    )

    assert results is not None
    assert [len(result.boxes) for result in results] == [1, 1]
    assert np.allclose(results[0].boxes.data, [[1.0, 2.0, 10.0, 12.0, 0.90, 0.0]])
    assert np.allclose(results[1].boxes.data, [[7.0, 8.0, 15.0, 18.0, 0.70, 0.0]])
    assert backend.last_predict_ms > 0.0
    assert set(backend.last_predict_breakdown_ms) == {"preprocess", "inference", "postprocess"}


def test_prepared_end2end_fast_path_rejects_unaligned_canvas() -> None:
    backend = object.__new__(UltralyticsBatchedByteTracker)
    backend.task = "detect"
    backend.model = SimpleNamespace(
        predictor=SimpleNamespace(
            model=SimpleNamespace(end2end=True, fp16=False),
            device=torch.device("cpu"),
        )
    )
    backend.confidence = 0.25

    assert backend._predict_prepared_end2end(
        [np.zeros((360, 640, 3), dtype=np.uint8)]
    ) is None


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
