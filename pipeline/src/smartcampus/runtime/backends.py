from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ..face.adaface_embedder import AdaFaceEmbedder
from ..person.ultralytics_batched import UltralyticsBatchedByteTracker
from ..config import (
    AppConfig,
    available_runtime_artifact,
    preferred_runtime_artifact,
)
from ..jetson_performance import is_jetson


def create_person_tracker(
    config: AppConfig,
    *,
    frame_rates: Sequence[float | int | None],
    inside_stream_indices: Iterable[int] = (),
    appearance_encoder: Any | None = None,
):
    """Build the detector/tracker/pose stack used by live and replay.

    Experiments may mutate a copied ``AppConfig`` before calling this factory,
    but production itself has no runtime model overrides: its input is the one
    tracked config.json.
    """
    rates = [float(rate) if rate is not None else 30.0 for rate in frame_rates]
    base = UltralyticsBatchedByteTracker(
        model_name=preferred_runtime_artifact(
            config.model.yolo_model,
            config.model.yolo_engine_path,
        ),
        tracker_name=config.model.tracker,
        confidence=config.model.person_confidence,
        task=config.model.yolo_task,
        detector_max_side=config.model.detector_max_side,
        detector_iou=config.model.detector_iou,
        stream_count=len(rates),
        frame_rates=rates,
        appearance_encoder=appearance_encoder,
    )
    if config.model.topdown_pose_model is None:
        return base

    from ..person.rtmpose_topdown import (
        INSIDE_POSE_BOTTOM_EDGE_RATIO,
        TopDownPoseTracker,
    )

    pose_gate_floor_ratios = {
        int(index): INSIDE_POSE_BOTTOM_EDGE_RATIO for index in inside_stream_indices
    }
    pose_runner = None
    pose_model = config.model.topdown_pose_model
    if config.model.topdown_pose_backend == "yolo_pose_grid":
        from ..person.yolo_pose_grid import YoloPoseGridRunner

        pose_runner = YoloPoseGridRunner(
            preferred_runtime_artifact(
                config.model.topdown_pose_model,
                config.model.topdown_pose_engine_path,
            ),
            input_size=config.model.topdown_pose_input,
        )
        pose_model = None
    elif config.model.topdown_pose_backend == "yolo_pose_frame":
        from ..person.yolo_pose_frame import YoloPoseFrameRunner

        pose_runner = YoloPoseFrameRunner(
            preferred_runtime_artifact(
                config.model.topdown_pose_model,
                config.model.topdown_pose_engine_path,
            ),
            input_size=config.model.topdown_pose_input,
        )
        pose_model = None

    return TopDownPoseTracker(
        base,
        pose_model=pose_model,
        pose_runner=pose_runner,
        pose_input=config.model.topdown_pose_input,
        detect_every=config.model.topdown_detect_every,
        pose_schedule=config.model.topdown_pose_schedule,
        pose_cache_frames=config.model.topdown_pose_cache_frames,
        adaptive_confirm=config.model.topdown_adaptive_confirm,
        pose_gate_floor_ratios=pose_gate_floor_ratios,
    )


def create_face_embedder(
    config: AppConfig,
    *,
    shared_embedding_source=None,
    with_detector: bool = True,
):
    if config.model.face_backend != "adaface":
        raise ValueError("The production face backend must be 'adaface'")
    require_tensorrt = is_jetson()
    configured_engine = config.model.adaface_engine_path
    engine_path = available_runtime_artifact(configured_engine)
    if require_tensorrt and engine_path is None:
        detail = (
            f"configured engine does not exist: {configured_engine}"
            if configured_engine
            else "no adaface_engine_path is configured"
        )
        raise RuntimeError(
            "Jetson production AdaFace requires its TensorRT engine; " + detail
        )
    return AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        engine_path=engine_path,
        require_tensorrt=require_tensorrt,
        face_config=config.face,
        shared_embedding_source=shared_embedding_source,
        detection_enabled=with_detector,
    )
