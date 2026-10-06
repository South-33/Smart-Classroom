from __future__ import annotations

from collections.abc import Sequence

from pipeline.production.recognition.adaface_embedder import AdaFaceEmbedder
from pipeline.production.tracking.tracker import BatchedPersonTracker
from pipeline.production.config import (
    AppConfig,
    available_runtime_artifact,
    preferred_runtime_artifact,
)
from pipeline.production.jetson_performance import is_jetson


def create_person_tracker(
    config: AppConfig,
    *,
    frame_rates: Sequence[float | int | None],
):
    """Build the single qualified detector/tracker/pose stack used in production."""
    rates = [float(rate) if rate is not None else 30.0 for rate in frame_rates]
    base = BatchedPersonTracker(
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
    )
    return attach_pose(config, base)


def attach_pose(config: AppConfig, base: BatchedPersonTracker):
    """Decorate owned person tracks using the shared production pose runner."""
    if config.model.topdown_pose_model is None:
        raise ValueError("The production pose model must be configured")
    if config.model.topdown_pose_backend != "yolo_pose_frame":
        raise ValueError("The production pose backend must be 'yolo_pose_frame'")

    from pipeline.production.pose.topdown_pose import PoseEnricher
    from pipeline.production.pose.yolo_pose_frame import YoloPoseFrameRunner

    pose_runner = YoloPoseFrameRunner(
        preferred_runtime_artifact(
            config.model.topdown_pose_model,
            config.model.topdown_pose_engine_path,
        ),
        input_size=config.model.topdown_pose_input,
        shared_graph_inputs=base.cuda_graph_inputs(),
    )

    return PoseEnricher(
        base,
        pose_runner=pose_runner,
        detect_every=config.model.topdown_detect_every,
        pose_schedule=config.model.topdown_pose_schedule,
        pose_cache_frames=config.model.topdown_pose_cache_frames,
        adaptive_confirm=config.model.topdown_adaptive_confirm,
    )


def create_face_embedder(
    config: AppConfig,
    *,
    shared_embedding_source=None,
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
        model_path=config.model.adaface_model_path,
        engine_path=engine_path,
        require_tensorrt=require_tensorrt,
        face_config=config.face,
        shared_embedding_source=shared_embedding_source,
    )
