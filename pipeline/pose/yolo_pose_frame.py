from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from pipeline.runtime.config import (
    DEFAULT_TOPDOWN_POSE_INPUT,
    DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
)

from pipeline.pose.body_pose import PoseKeypoints
from pipeline.detection.prepare import (
    detector_to_original_points,
    detector_to_original_xyxy,
    detector_to_original_xyxy_batch,
)
from pipeline.runtime.timing_trace import stage_marker


POSE_PERSON_CONFIDENCE = 0.01
POSE_MAX_DETECTIONS = 50
POSE_MATCH_MIN_IOU = 0.15


@dataclass(slots=True)
class PoseFrameDetections:
    boxes: np.ndarray
    confidences: np.ndarray
    keypoints: np.ndarray


def decode_end2end_pose_rows(
    rows: np.ndarray,
    *,
    confidence: float = POSE_PERSON_CONFIDENCE,
    max_detections: int = POSE_MAX_DETECTIONS,
) -> PoseFrameDetections:
    """Decode one end-to-end YOLO-pose output without Results plumbing."""

    if rows.ndim != 2 or rows.shape[-1] < 7 or (rows.shape[-1] - 6) % 3 != 0:
        raise ValueError(f"unsupported end-to-end pose row shape: {rows.shape}")
    confident = rows[
        (rows[:, 4] > float(confidence)) & (rows[:, 5] == 0.0)
    ]
    if confident.shape[0] > max_detections:
        order = np.argsort(-confident[:, 4], kind="stable")[:max_detections]
        confident = confident[order]
    return PoseFrameDetections(
        boxes=np.ascontiguousarray(confident[:, :4], dtype=np.float32),
        confidences=np.ascontiguousarray(confident[:, 4], dtype=np.float32),
        keypoints=np.ascontiguousarray(
            confident[:, 6:].reshape(-1, (rows.shape[-1] - 6) // 3, 3),
            dtype=np.float32,
        ),
    )


def match_pose_to_tracks(
    detections: PoseFrameDetections,
    track_boxes: dict[int, tuple[float, float, float, float]],
    *,
    detector_shape: tuple[int, int],
    original_shape: tuple[int, int],
    min_iou: float = POSE_MATCH_MIN_IOU,
) -> dict[int, PoseKeypoints]:
    """Attach full-frame pose candidates to detector-owned track boxes.

    The detector/tracker remains the authority for person existence and track
    identity. Pose may only decorate an existing track, and matching is
    one-to-one so an ambiguous pose candidate cannot be copied onto two people.
    """

    if not track_boxes or len(detections.boxes) == 0 or detections.keypoints.size == 0:
        return {}

    restored_boxes = (
        detector_to_original_xyxy_batch(
            detections.boxes, detector_shape, original_shape
        )
        if len(detections.boxes) >= 6
        else np.asarray(
            [
                detector_to_original_xyxy(box, detector_shape, original_shape)
                for box in detections.boxes
            ],
            dtype=np.float64,
        ).reshape(-1, 4)
    )
    pose_boxes = restored_boxes
    tracks = np.asarray(list(track_boxes.values()), dtype=np.float64)
    tx1, ty1, tx2, ty2 = tracks[:, 0:1], tracks[:, 1:2], tracks[:, 2:3], tracks[:, 3:4]
    px1, py1, px2, py2 = pose_boxes[:, 0], pose_boxes[:, 1], pose_boxes[:, 2], pose_boxes[:, 3]
    iw = np.maximum(0.0, np.minimum(tx2, px2) - np.maximum(tx1, px1))
    ih = np.maximum(0.0, np.minimum(ty2, py2) - np.maximum(ty1, py1))
    intersection = iw * ih
    union = (
        np.maximum(0.0, tx2 - tx1) * np.maximum(0.0, ty2 - ty1)
        + np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
        - intersection
    )
    min_iou_f = float(min_iou)
    if min_iou_f > 0.0:
        eligible_track_indices, eligible_candidate_indices = np.nonzero(
            (union > 0.0) & (intersection >= min_iou_f * union)
        )
    else:
        overlaps_all = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.0)
        eligible_track_indices, eligible_candidate_indices = np.nonzero(~(overlaps_all < min_iou_f))
    track_ids = list(track_boxes)
    n_eligible = len(eligible_track_indices)
    if n_eligible == 0:
        return {}
    if n_eligible == 1:
        track_id = int(track_ids[int(eligible_track_indices[0])])
        candidate_index = int(eligible_candidate_indices[0])
        points = detector_to_original_points(
            detections.keypoints[candidate_index : candidate_index + 1],
            detector_shape,
            original_shape,
        )[0]
        return {track_id: tuple(map(tuple, points[:, :3].tolist()))}

    eligible_union = union[eligible_track_indices, eligible_candidate_indices]
    eligible_overlaps = np.divide(
        intersection[eligible_track_indices, eligible_candidate_indices],
        eligible_union,
        out=np.zeros(n_eligible, dtype=np.float64),
        where=eligible_union > 0.0,
    )
    t_sel = tracks[eligible_track_indices]
    p_sel = pose_boxes[eligible_candidate_indices]
    dx = (
        ((p_sel[:, 0] + p_sel[:, 2]) - (t_sel[:, 0] + t_sel[:, 2]))
        * 0.5
        / np.maximum(1.0, t_sel[:, 2] - t_sel[:, 0])
    )
    dy = (
        ((p_sel[:, 1] + p_sel[:, 3]) - (t_sel[:, 1] + t_sel[:, 3]))
        * 0.5
        / np.maximum(1.0, t_sel[:, 3] - t_sel[:, 1])
    )
    center_distance = np.sqrt(dx * dx + dy * dy)
    eligible_scores = (
        eligible_overlaps * 4.0
        - center_distance
        + np.asarray(detections.confidences, dtype=np.float64)[eligible_candidate_indices] * 0.05
    )
    if n_eligible <= 24:
        pairs = sorted(
            zip(
                eligible_scores.tolist(),
                eligible_overlaps.tolist(),
                (int(track_ids[i]) for i in eligible_track_indices.tolist()),
                eligible_candidate_indices.tolist(),
            ),
            reverse=True,
        )
        ordered = ((track_id, candidate_index) for _score, _overlap, track_id, candidate_index in pairs)
    else:
        eligible_track_ids = np.asarray(track_ids, dtype=np.int64)[eligible_track_indices]
        order = np.lexsort(
            (-eligible_candidate_indices, -eligible_track_ids, -eligible_overlaps, -eligible_scores)
        )
        ordered = zip(eligible_track_ids[order].tolist(), eligible_candidate_indices[order].tolist())

    matched_tracks: set[int] = set()
    matched_candidates: set[int] = set()
    selected: list[tuple[int, int]] = []
    max_matches = min(len(track_ids), len(pose_boxes))
    for track_id, candidate_index in ordered:
        if track_id in matched_tracks or candidate_index in matched_candidates:
            continue
        selected.append((track_id, candidate_index))
        matched_tracks.add(track_id)
        matched_candidates.add(candidate_index)
        if len(selected) == max_matches:
            break
    if not selected:
        return {}
    selected_indices = [candidate_index for _track_id, candidate_index in selected]
    restored_selected = detector_to_original_points(
        detections.keypoints[selected_indices],
        detector_shape,
        original_shape,
    )
    output: dict[int, PoseKeypoints] = {}
    for pos, (track_id, _candidate_index) in enumerate(selected):
        output[track_id] = tuple(map(tuple, restored_selected[pos, :, :3].tolist()))
    return output


class YoloPoseFrameRunner:
    """Run YOLO-pose on the same prepared frame tensor used by YOLO detect."""

    backend_name = "yolo_pose_frame"

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: tuple[int, int] = DEFAULT_TOPDOWN_POSE_INPUT,
        shared_graph_inputs: dict[tuple[int, ...], Any] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        width, height = (int(input_size[0]), int(input_size[1]))
        if width < 32 or height < 32 or width % 32 or height % 32:
            raise ValueError("YOLO pose frame input must be stride-32 aligned")
        self.input_size = (width, height)
        from pipeline.runtime.tensorrt_graph import YoloCudaGraphs, load_direct_tensorrt_yolo

        direct_model = load_direct_tensorrt_yolo(self.model_path, task="pose")
        if direct_model is not None:
            self.model = direct_model
        else:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError("Ultralytics is required for YOLO pose inference") from exc
            self.model = YOLO(self.model_path, task="pose")
        self.forensic_trace_enabled = False
        self.last_timeline: dict[str, dict[str, object]] | None = None
        self.last_preprocess_worker_timelines: list[dict[str, dict[str, object]]] = []
        self._output_cpu = None
        self._pending_shared_inference = None
        self._last_shared_inference_wall_ms = None
        self.batch_seconds: dict[int, float] = {}
        self.last_finished_at = 0.0
        self.enrollment_prepare_seconds = .001

        warm = np.full((height, width, 3), 114, dtype=np.uint8)
        if not getattr(self.model, "is_direct_tensorrt", False):
            self.model.predict(
                warm,
                imgsz=(height, width),
                conf=POSE_PERSON_CONFIDENCE,
                classes=[0],
                max_det=POSE_MAX_DETECTIONS,
                verbose=False,
            )

        self._cuda_graphs = YoloCudaGraphs.for_backend(
            self.model.predictor.model,
            shared_inputs=shared_graph_inputs,
            max_batch_size=DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
        )
        inputs = (
            {shape[0]: model_input for shape, model_input in self._cuda_graphs.input_buffers().items()}
            if self._cuda_graphs is not None
            else {batch: None for batch in range(1, DEFAULT_TOPDOWN_POSE_ENGINE_BATCH + 1)}
        )
        for batch, model_input in inputs.items():
            durations = []
            for iteration in range(3):
                started = time.monotonic()
                self.infer_frames([warm] * batch, model_input=model_input)
                if iteration:
                    durations.append(time.monotonic() - started)
            self.batch_seconds[batch] = max(durations)

    @property
    def runtime_artifact(self) -> str:
        return self.model_path

    @property
    def runtime(self) -> str:
        return "tensorrt" if Path(self.model_path).suffix.lower() == ".engine" else "pytorch"

    def close(self) -> None:
        graphs = getattr(self, "_cuda_graphs", None)
        if graphs is not None:
            graphs.close()
            self._cuda_graphs = None
        self._pending_shared_inference = None
        if hasattr(self.model, "close"):
            self.model.close()
        self.model = None

    def prelaunch_shared_tensor(self, model_input: Any) -> bool:
        """Queue qualified camera-only pose GPU work before CPU tracking."""
        if self.model is None or self._pending_shared_inference is not None:
            return False
        predictor = getattr(self.model, "predictor", None)
        backend = getattr(predictor, "model", None)
        graphs = getattr(self, "_cuda_graphs", None)
        if predictor is None or backend is None or graphs is None:
            return False
        try:
            import torch
        except ImportError:
            return False
        if not isinstance(model_input, torch.Tensor) or model_input.ndim != 4:
            return False
        expected_dtype = torch.float16 if bool(getattr(backend, "fp16", False)) else torch.float32
        if model_input.dtype != expected_dtype:
            return False
        pending = graphs.launch(model_input)
        if pending is None:
            return False
        self._pending_shared_inference = (
            int(model_input.data_ptr()),
            tuple(int(value) for value in model_input.shape),
            time.perf_counter(),
            pending,
        )
        return True

    def prepare_mixed_input(self, shared_input: Any, camera_indices: list[int], enrollment_frames: list[np.ndarray]) -> Any:
        """Reuse camera tensors and upload only new enrollment canvases."""
        import torch

        started = time.monotonic()
        total = len(camera_indices) + len(enrollment_frames)
        if shared_input is None:
            if camera_indices or self._cuda_graphs is None:
                return None
            width, height = self.input_size
            dtype = torch.float16 if self.model.predictor.model.fp16 else torch.float32
            destination_input = self._cuda_graphs.input_buffer((total, 3, height, width), dtype=dtype)
            if destination_input is None:
                return None
        else:
            destination_input = shared_input
        if shared_input is not None and int(shared_input.shape[0]) < total:
            destination_input = self._cuda_graphs.input_buffer(
                (total, *shared_input.shape[1:]), dtype=shared_input.dtype
            )
            if destination_input is None:
                return None
        # Snapshot only aliased in-place reorders (e.g. B,A); keep ordered batches zero-copy.
        aliased_reorder = (
            destination_input is shared_input
            and any(source < destination for destination, source in enumerate(camera_indices))
        )
        camera_sources = (
            shared_input[camera_indices]
            if aliased_reorder else shared_input
        )
        for destination, source in enumerate(camera_indices):
            if destination_input is not shared_input or destination != source:
                destination_input[destination].copy_(
                    camera_sources[destination] if aliased_reorder else camera_sources[source]
                )
        for index, frame in enumerate(enrollment_frames, start=len(camera_indices)):
            rgb = np.ascontiguousarray(frame[..., ::-1].transpose(2, 0, 1))
            destination_input[index].copy_(torch.from_numpy(rgb))
            destination_input[index].div_(255.0)
        self.enrollment_prepare_seconds = max(
            time.monotonic() - started, self.enrollment_prepare_seconds * .98
        )
        return destination_input[:total]

    def _finish_timing(self, batch: int, started: float) -> None:
        self.last_finished_at = time.monotonic()
        elapsed = self.last_finished_at - started
        previous = self.batch_seconds.get(batch, elapsed)
        self.batch_seconds[batch] = max(elapsed, previous * .98)

    def _predict_shared_tensor(self, model_input: Any) -> Any | None:
        if self.model is None:
            raise RuntimeError("YOLO pose runner is closed")
        predictor = getattr(self.model, "predictor", None)
        backend = getattr(predictor, "model", None)
        if predictor is None or backend is None or not bool(getattr(backend, "end2end", False)):
            return None
        try:
            import torch
        except ImportError:
            return None
        if not isinstance(model_input, torch.Tensor) or model_input.ndim != 4:
            return None
        expected_dtype = torch.float16 if bool(getattr(backend, "fp16", False)) else torch.float32
        if model_input.dtype != expected_dtype:
            return None
        self._last_shared_inference_wall_ms = None
        graphs = getattr(self, "_cuda_graphs", None)
        pending_shared = self._pending_shared_inference
        if pending_shared is not None:
            pointer, shape, launched_at, pending = pending_shared
            if graphs is None:
                raise RuntimeError("prelaunched pose graph is no longer available")
            if pointer != int(model_input.data_ptr()) or shape != tuple(int(value) for value in model_input.shape):
                raise RuntimeError("prelaunched pose input changed before completion")
            self._pending_shared_inference = None
            prediction = graphs.finish(pending)
            self._last_shared_inference_wall_ms = (time.perf_counter() - launched_at) * 1000.0
        else:
            prediction = graphs.forward(model_input) if graphs is not None else None
        graph_completed = prediction is not None
        if prediction is None:
            prediction = predictor.inference(model_input)
        if isinstance(prediction, (list, tuple)):
            if len(prediction) != 1:
                return None
            prediction = prediction[0]
        if (
            not isinstance(prediction, torch.Tensor)
            or prediction.ndim != 3
            or prediction.shape[0] != model_input.shape[0]
            or prediction.shape[-1] < 7
        ):
            return None
        # CUDA graphs sync their private stream internally; only generic fallback needs an explicit barrier.
        if not graph_completed:
            torch.cuda.synchronize(prediction.device)
        return prediction

    def infer_frames(
        self,
        detector_frames: list[np.ndarray] | None,
        *,
        model_input: Any | None = None,
    ) -> tuple[list[PoseFrameDetections], float, float, float]:
        started_at = time.monotonic()
        if not detector_frames and model_input is None:
            self.last_timeline = None
            return [], 0.0, 0.0, 0.0
        if self.model is None:
            raise RuntimeError("YOLO pose runner is closed")
        expected_shape = (self.input_size[1], self.input_size[0])
        if detector_frames:
            shape = tuple(int(value) for value in detector_frames[0].shape[:2])
            if any(
                tuple(int(value) for value in frame.shape[:2]) != shape
                for frame in detector_frames
            ):
                raise ValueError("pose detector frames must share one batch shape")
            if shape != expected_shape:
                raise ValueError(
                    f"pose detector frame shape must be {expected_shape}, got {shape}"
                )
            batch_size = len(detector_frames)
        else:
            shape = expected_shape
            batch_size = int(getattr(model_input, "shape", [0])[0])
            if batch_size <= 0:
                raise ValueError("pose model_input must contain at least one frame")

        timeline: dict[str, dict[str, object]] | None = (
            {} if self.forensic_trace_enabled else None
        )

        def mark(name: str) -> None:
            if timeline is not None:
                timeline[name] = stage_marker(scheduler_detail=True)

        mark("pose_start")
        preprocess_ms = 0.0
        inference_ms = 0.0
        postprocess_ms = 0.0

        if model_input is not None and int(getattr(model_input, "shape", [0])[0]) == batch_size:
            started = time.perf_counter()
            prediction = self._predict_shared_tensor(model_input)
            call_ms = (time.perf_counter() - started) * 1000.0
            inference_ms += (
                self._last_shared_inference_wall_ms
                if self._last_shared_inference_wall_ms is not None
                else call_ms
            )
            if prediction is not None:
                mark("pose_inference_end")
                started = time.perf_counter()
                from pipeline.runtime.tensorrt_graph import copy_to_reusable_cpu

                self._output_cpu, rows_by_frame = copy_to_reusable_cpu(
                    prediction.detach(),
                    getattr(self, "_output_cpu", None),
                )
                output = [decode_end2end_pose_rows(rows) for rows in rows_by_frame]
                postprocess_ms += (time.perf_counter() - started) * 1000.0
                mark("pose_postprocess_end")
                self.last_timeline = timeline
                self._finish_timing(batch_size, started_at)
                return output, preprocess_ms, inference_ms, postprocess_ms

        if not detector_frames:
            raise RuntimeError(
                "shared pose model input was not accepted and no detector frames "
                "were supplied for the canonical fallback"
            )

        if getattr(self.model, "is_direct_tensorrt", False):
            import torch

            started = time.perf_counter()
            predictor = self.model.predictor
            dtype = torch.float16 if predictor.model.fp16 else torch.float32
            stacked = np.ascontiguousarray(np.stack(detector_frames, axis=0))
            bgr = torch.from_numpy(stacked).to(device=predictor.device, non_blocking=False)
            rgb = bgr[..., (2, 1, 0)].permute(0, 3, 1, 2).contiguous()
            direct_input = rgb.to(dtype=dtype)
            direct_input.mul_(1.0 / 255.0)
            preprocess_ms += (time.perf_counter() - started) * 1000.0
            started = time.perf_counter()
            prediction = self._predict_shared_tensor(direct_input)
            call_ms = (time.perf_counter() - started) * 1000.0
            inference_ms += (
                self._last_shared_inference_wall_ms
                if self._last_shared_inference_wall_ms is not None
                else call_ms
            )
            if prediction is not None:
                mark("pose_inference_end")
                started = time.perf_counter()
                from pipeline.runtime.tensorrt_graph import copy_to_reusable_cpu

                self._output_cpu, rows_by_frame = copy_to_reusable_cpu(
                    prediction.detach(),
                    getattr(self, "_output_cpu", None),
                )
                output = [decode_end2end_pose_rows(rows) for rows in rows_by_frame]
                postprocess_ms += (time.perf_counter() - started) * 1000.0
                mark("pose_postprocess_end")
                self.last_timeline = timeline
                self._finish_timing(batch_size, started_at)
                return output, preprocess_ms, inference_ms, postprocess_ms

        started = time.perf_counter()
        results = self.model.predict(
            detector_frames,
            imgsz=shape,
            conf=POSE_PERSON_CONFIDENCE,
            classes=[0],
            max_det=POSE_MAX_DETECTIONS,
            verbose=False,
        )
        call_ms = (time.perf_counter() - started) * 1000.0
        speed = getattr(results[0], "speed", {}) if results else {}
        batch_size = len(results)
        preprocess_ms = float(speed.get("preprocess", 0.0) or 0.0) * batch_size
        model_post_ms = float(speed.get("postprocess", 0.0) or 0.0) * batch_size
        inference_ms = max(0.0, call_ms - preprocess_ms - model_post_ms)
        postprocess_ms = model_post_ms
        mark("pose_inference_end")

        started = time.perf_counter()
        output: list[PoseFrameDetections] = []
        for result in results:
            cpu_result = result.cpu() if hasattr(result, "cpu") else result
            boxes = getattr(cpu_result, "boxes", None)
            keypoints = getattr(cpu_result, "keypoints", None)
            if boxes is None or keypoints is None or len(boxes) == 0:
                output.append(
                    PoseFrameDetections(
                        boxes=np.empty((0, 4), dtype=np.float32),
                        confidences=np.empty((0,), dtype=np.float32),
                        keypoints=np.empty((0, 17, 3), dtype=np.float32),
                    )
                )
                continue
            output.append(
                PoseFrameDetections(
                    boxes=np.asarray(boxes.xyxy.numpy(), dtype=np.float32),
                    confidences=np.asarray(boxes.conf.numpy(), dtype=np.float32).reshape(-1),
                    keypoints=np.asarray(keypoints.data.numpy(), dtype=np.float32),
                )
            )
        postprocess_ms += (time.perf_counter() - started) * 1000.0
        mark("pose_postprocess_end")
        self.last_timeline = timeline
        self._finish_timing(batch_size, started_at)
        return output, preprocess_ms, inference_ms, postprocess_ms
