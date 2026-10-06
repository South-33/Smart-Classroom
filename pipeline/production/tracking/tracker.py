from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any, Callable

import numpy as np
import torch

from pipeline.production.detection.prepare import (
    PERSON_CLASS_NAME,
    detector_imgsz_for_shape,
    detector_to_original_points,
    detector_to_original_xyxy,
    warmup_tensorrt_detector,
)
from pipeline.production.pose.body_pose import PoseKeypoints, estimate_pose_direction
from pipeline.production.timing_trace import stage_marker
from pipeline.production.pipeline_contract import CANONICAL_DETECTOR_NMS
from pipeline.production.types import PersonTrack


AUXILIARY_DISPLAY_CLASSES = {
    62: "tv",
    63: "laptop",
    67: "cell phone",
}


def split_prepared_end2end_rows(
    rows: np.ndarray,
    *,
    confidence: float,
    person_confidence: float | None = None,
    person_iou: float | None = None,
    person_limit: int = 50,
    auxiliary_limit: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Split the tiny copied TRT output into person and display evidence.

    The detector forward is unchanged. Phone/laptop/TV rows are retained only
    as auxiliary PAD-routing evidence and are never sent to the person tracker.
    """

    values = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    normal_confidence = float(confidence)
    tracker_confidence = (
        normal_confidence if person_confidence is None else float(person_confidence)
    )
    scores = values[:, 4]
    class_ids = values[:, 5]
    auxiliary_classes = (
        (class_ids == 62.0)
        | (class_ids == 63.0)
        | (class_ids == 67.0)
    )
    auxiliary = values[
        (scores > normal_confidence) & auxiliary_classes
    ][: max(0, int(auxiliary_limit))]
    people = values[
        (scores > tracker_confidence) & (class_ids == 0.0)
    ][: max(0, int(person_limit))]
    if person_iou is not None and len(people) > 1:
        # Low-score recovery exposes duplicate end-to-end predictions. Apply
        # the configured detector overlap policy before they compete in tracking.
        order = np.argsort(-people[:, 4], kind="stable")
        area = np.prod(np.maximum(people[:, 2:4] - people[:, :2], 0), axis=1)
        keep = []
        while len(order):
            index = order[0]
            keep.append(index)
            others = order[1:]
            intersection = np.prod(np.maximum(
                np.minimum(people[index, 2:4], people[others, 2:4])
                - np.maximum(people[index, :2], people[others, :2]), 0,
            ), axis=1)
            iou = intersection / np.maximum(area[index] + area[others] - intersection, 1e-7)
            order = others[iou <= person_iou]
        people = people[keep]
    return (
        np.asarray(people, dtype=np.float32),
        np.asarray(auxiliary, dtype=np.float32),
    )


@dataclass(frozen=True, slots=True)
class AuxiliaryDetection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str


@dataclass(slots=True)
class BatchedTrackResult:
    person_tracks: list[PersonTrack]
    detector_imgsz: tuple[int, int] | None
    auxiliary_detections: tuple[AuxiliaryDetection, ...] = ()
    tracker_active_ids: tuple[int, ...] = ()
    tracker_lost_ids: tuple[int, ...] = ()
    detection_rows: np.ndarray | None = None
    detection_frame_shape: tuple[int, int] | None = None


def common_detector_imgsz(
    detector_imgszs: list[tuple[int, int] | None],
) -> tuple[int, int] | None:
    """Return the smallest rectangular canvas that fits every stream target."""
    resolved = [size for size in detector_imgszs if size is not None]
    if not resolved or len(resolved) != len(detector_imgszs):
        return None
    return (
        max(size[0] for size in resolved),
        max(size[1] for size in resolved),
    )


class BatchedPersonTracker:
    """Shared YOLO inference with one TrackTrack owner per camera."""
    def __init__(
        self,
        *,
        model_name: str,
        tracker_name: str,
        confidence: float,
        task: str = "detect",
        detector_max_side: int | None = None,
        detector_iou: float | None = None,
        stream_count: int = 2,
        frame_rate: int = 30,
        frame_rates: list[float | int | None] | tuple[float | int | None, ...] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
            from ultralytics.trackers.track import YAML, check_yaml
            from ultralytics.utils import IterableSimpleNamespace
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

        self.task = str(task).strip().lower()
        if self.task not in {"detect", "pose"}:
            raise ValueError("task must be 'detect' or 'pose'")
        self.model = YOLO(model_name, task=self.task)
        warmup_tensorrt_detector(
            self.model,
            model_name,
            detector_max_side,
            batch_size=max(1, int(stream_count)),
        )
        self.detector_runtime_artifact = str(model_name)
        self.detector_runtime = (
            "tensorrt"
            if Path(str(model_name)).suffix.lower() == ".engine"
            else "pytorch"
        )
        tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_name)))
        # Ultralytics' normal ``model.track`` path fills this field from the
        # predictor device. The direct batched adapter constructs trackers
        # itself, so fill it explicitly; otherwise AutoBackend receives a
        # CUDA device with ``index=None`` and Jetson ONNX Runtime can reject
        # the provider options before falling back to CPU.
        model_device = getattr(self.model, "device", None)
        if isinstance(model_device, torch.device) and model_device.type == "cuda":
            tracker_cfg.device = torch.device(
                f"cuda:{model_device.index if model_device.index is not None else 0}"
            )
        elif isinstance(model_device, torch.device):
            tracker_cfg.device = model_device
        else:
            tracker_cfg.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._tracker_cfg = tracker_cfg
        self._configure_tracker()
        self._tracker_count = max(1, int(stream_count))
        self._default_frame_rate = max(1, int(frame_rate))
        self.trackers = []
        self.frame_rates: tuple[int, ...] = ()
        self.set_frame_rates(frame_rates)
        self.confidence = float(confidence)
        # Trackers with a low-confidence recovery stage must actually receive
        # those detections. Keep the normal configured confidence for auxiliary
        # evidence and use the tracker's low tier only for person tracking.
        tracker_low_threshold = float(
            getattr(self._tracker_cfg, "track_low_thresh", self.confidence)
        )
        self.tracking_confidence = min(self.confidence, tracker_low_threshold)
        self.detector_max_side = detector_max_side
        self.detector_iou = detector_iou
        self.last_predict_ms = 0.0
        self.last_predict_breakdown_ms: dict[str, float] = {}
        self.last_predict_timeline: dict[str, dict[str, Any]] | None = None
        self.forensic_trace_enabled = False
        self.last_pose_decode_ms = 0.0
        self.last_tracking_ms = 0.0
        self.last_tracking_ms_by_stream: tuple[float, ...] = ()
        self.last_detection_counts: tuple[int, ...] = ()
        self.last_detection_records: tuple[list[list[float]], ...] = ()
        self.last_tracker_state_counts: tuple[tuple[int, int], ...] = ()
        self._prepared_input_key: tuple[object, ...] | None = None
        self._prepared_cuda_uint8: torch.Tensor | None = None
        self._prepared_cuda_rgb: torch.Tensor | None = None
        self._prepared_cuda_input: torch.Tensor | None = None
        self._prepared_rgb_index: torch.Tensor | None = None
        self._prepared_output_cpu: torch.Tensor | None = None
        # Borrowed by the downstream pose model during the same observation
        # tick. It is valid only until the next detector call and must never be
        # retained by pose/recognition code.
        self.last_prepared_model_input: torch.Tensor | None = None
        from pipeline.production.tensorrt_graph import YoloCudaGraphs

        self._cuda_graphs = YoloCudaGraphs.for_backend(
            getattr(getattr(self.model, "predictor", None), "model", None)
        )

    def set_forensic_trace(self, enabled: bool) -> None:
        self.forensic_trace_enabled = bool(enabled)

    def _configure_tracker(self) -> None:
        from ultralytics.trackers.track_tracker import TRACKTRACK

        if str(self._tracker_cfg.tracker_type).strip().lower() != "tracktrack":
            raise ValueError(
                "Production tracking requires TrackTrack; "
                "use pipeline/experiments/vision for comparisons"
            )
        if bool(getattr(self._tracker_cfg, "with_reid", False)):
            raise ValueError("Production TrackTrack must keep body ReID disabled")
        if str(getattr(self._tracker_cfg, "gmc_method", "none")).strip().lower() != "none":
            raise ValueError("Production TrackTrack must keep GMC disabled for fixed cameras")
        self.tracker_type = "tracktrack"
        self._tracker_type = TRACKTRACK

    def _make_tracker(self, rate: int):
        del rate
        return self._tracker_type(args=self._tracker_cfg)

    def _update_tracker(self, tracker, boxes, frame):
        # Fixed-camera TrackTrack runs motion-only: no GMC and no body ReID.
        return tracker.update(boxes, img=None)

    def _predict_kwargs(
        self,
        *,
        imgsz: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Return the one canonical Ultralytics prediction policy."""
        task = str(getattr(self, "task", "detect"))
        predict_kwargs: dict[str, Any] = {
            "conf": float(getattr(self, "tracking_confidence", self.confidence)),
            "classes": [0, 62, 63, 67] if task == "detect" else [0],
            "max_det": 50,
            "verbose": False,
        }
        if task == "detect":
            predict_kwargs["nms"] = CANONICAL_DETECTOR_NMS
        if self.detector_iou is not None:
            predict_kwargs["iou"] = float(self.detector_iou)
        if imgsz is not None:
            predict_kwargs["imgsz"] = imgsz
        return predict_kwargs

    def _compact_detect_results(
        self,
        results: list[Any],
        frames: list[np.ndarray],
    ) -> list[Any]:
        """Normalize generic Ultralytics detect results to the production row policy."""
        if str(getattr(self, "task", "detect")) != "detect":
            return results

        from ultralytics.engine.results import Boxes

        compact_results: list[Any] = []
        for frame, result in zip(frames, results, strict=True):
            if len(result.boxes) == 0:
                # Preserve the empty-scene fast path: callers can skip both
                # host transfer and tracker update when no live track exists.
                compact_results.append(result)
                continue
            raw_boxes = result.boxes.cpu().numpy()
            raw_data = getattr(raw_boxes, "data", raw_boxes)
            if not isinstance(raw_data, (np.ndarray, torch.Tensor)):
                # Synthetic/alternate wrappers may expose only the object the
                # tracker consumes. They cannot be normalized, but remain
                # valid for the generic tracker path.
                compact_results.append(result)
                continue
            rows = np.asarray(raw_data, dtype=np.float32).reshape(-1, 6)
            people, auxiliary = split_prepared_end2end_rows(
                rows,
                confidence=self.confidence,
                person_confidence=float(
                    getattr(self, "tracking_confidence", self.confidence)
                ),
                person_iou=self.detector_iou,
            )
            compact_results.append(
                SimpleNamespace(
                    boxes=Boxes(
                        np.asarray(people, dtype=np.float32),
                        orig_shape=frame.shape[:2],
                    ),
                    keypoints=None,
                    names=getattr(result, "names", {0: PERSON_CLASS_NAME}),
                    auxiliary_rows=np.asarray(auxiliary, dtype=np.float32),
                    speed=getattr(result, "speed", {}),
                )
            )
        return compact_results

    def tracker_settings(self) -> dict[str, object]:
        """Return the canonical tracker policy for run evidence."""
        names = (
            "tracker_type", "track_high_thresh", "track_low_thresh",
            "new_track_thresh", "track_buffer", "match_thresh",
            "lost_match_thr", "iou_weight", "reid_weight", "conf_weight",
            "angle_weight", "penalty_p", "penalty_q", "reduce_step",
            "tai_thr", "min_track_len", "gmc_method", "with_reid", "model",
        )
        return {
            name: getattr(self._tracker_cfg, name)
            for name in names
            if hasattr(self._tracker_cfg, name)
        }

    def cuda_graph_inputs(self) -> dict[tuple[int, ...], torch.Tensor] | None:
        graphs = getattr(self, "_cuda_graphs", None)
        return None if graphs is None else graphs.input_buffers()

    def set_frame_rates(
        self,
        frame_rates: list[float | int | None] | tuple[float | int | None, ...] | None,
    ) -> None:
        if frame_rates is None:
            resolved_frame_rates = [self._default_frame_rate] * self._tracker_count
        else:
            resolved_frame_rates = [
                int(round(float(rate)))
                if rate is not None and float(rate) > 0.0
                else self._default_frame_rate
                for rate in frame_rates
            ]
            if len(resolved_frame_rates) < self._tracker_count:
                resolved_frame_rates.extend(
                    [self._default_frame_rate] * (self._tracker_count - len(resolved_frame_rates))
                )
            resolved_frame_rates = resolved_frame_rates[: self._tracker_count]
        self.trackers = [self._make_tracker(rate) for rate in resolved_frame_rates]
        self.frame_rates = tuple(max(1, rate) for rate in resolved_frame_rates)

    def _prepared_end2end_input(
        self,
        model_frames: list[np.ndarray],
        *,
        device: object,
        fp16: bool,
    ) -> torch.Tensor:
        """Copy prepared camera frames into reusable CUDA model-input buffers."""

        batch_size = len(model_frames)
        height, width = (int(value) for value in model_frames[0].shape[:2])
        input_dtype = torch.float16 if fp16 else torch.float32
        key = (batch_size, height, width, str(device), input_dtype)
        if getattr(self, "_prepared_input_key", None) != key:
            self._prepared_cuda_uint8 = torch.empty(
                (batch_size, height, width, 3),
                dtype=torch.uint8,
                device=device,
            )
            self._prepared_cuda_rgb = torch.empty(
                (batch_size, 3, height, width),
                dtype=torch.uint8,
                device=device,
            )
            graph_input = None
            graphs = getattr(self, "_cuda_graphs", None)
            if graphs is not None:
                graph_input = graphs.input_buffer(
                    (batch_size, 3, height, width),
                    dtype=input_dtype,
                )
            self._prepared_cuda_input = (
                graph_input
                if graph_input is not None
                else torch.empty(
                    (batch_size, 3, height, width),
                    dtype=input_dtype,
                    device=device,
                )
            )
            self._prepared_rgb_index = torch.tensor(
                [2, 1, 0],
                dtype=torch.long,
                device=device,
            )
            self._prepared_input_key = key

        cuda_uint8 = self._prepared_cuda_uint8
        cuda_rgb = self._prepared_cuda_rgb
        cuda_input = self._prepared_cuda_input
        rgb_index = self._prepared_rgb_index
        assert cuda_uint8 is not None
        assert cuda_rgb is not None
        assert cuda_input is not None
        assert rgb_index is not None

        # The two camera frames are already detector-sized and independently
        # owned for this model batch. Copy them straight into their persistent
        # CUDA slots instead of allocating/copying a temporary host B2 array.
        for index, frame in enumerate(model_frames):
            cuda_uint8[index].copy_(torch.from_numpy(frame), non_blocking=True)
        torch.index_select(
            cuda_uint8.permute(0, 3, 1, 2),
            1,
            rgb_index,
            out=cuda_rgb,
        )
        # Convert uint8 -> model dtype and normalize in one CUDA kernel. The
        # previous copy_ + mul_ sequence launched twice for the same tensor.
        torch.mul(cuda_rgb, 1.0 / 255.0, out=cuda_input)
        return cuda_input

    def _predict_prepared_end2end(
        self,
        model_frames: list[np.ndarray],
    ) -> list[SimpleNamespace] | None:
        """Run the narrow production TensorRT detect path without generic predictor plumbing.

        YOLO26 TensorRT exports end-to-end detections as a small ``B x N x 6``
        tensor (xyxy, confidence, class). For already-letterboxed production
        frames, uploading uint8 first and doing channel/layout/fp16 conversion
        on the GPU is cheaper on Orin than building a float BCHW CPU batch.
        Copying the tiny end-to-end output back to CPU is also cheaper than
        constructing/filtering Ultralytics ``Results`` on GPU.

        Return ``None`` when the loaded backend is not the qualified end-to-end
        detect shape so callers transparently fall back to ``model.predict``.
        """

        predictor = getattr(self.model, "predictor", None)
        backend = getattr(predictor, "model", None)
        if (
            self.task != "detect"
            or predictor is None
            or backend is None
            or not bool(getattr(backend, "end2end", False))
            or not model_frames
            or any(
                frame.ndim != 3
                or frame.shape[0] % 32 != 0
                or frame.shape[1] % 32 != 0
                for frame in model_frames
            )
        ):
            return None

        from ultralytics.engine.results import Boxes

        timeline: dict[str, dict[str, Any]] = {}

        def mark(name: str) -> None:
            timeline[name] = stage_marker(
                scheduler_detail=bool(getattr(self, "forensic_trace_enabled", False)),
            )

        mark("predict_start")
        predict_started_ns = timeline["predict_start"]["wall_ns"]
        preprocess_started_ns = predict_started_ns
        image_tensor = self._prepared_end2end_input(
            model_frames,
            device=getattr(predictor, "device", None),
            fp16=bool(getattr(backend, "fp16", False)),
        )
        self.last_prepared_model_input = image_tensor
        mark("preprocess_end")
        preprocess_end_ns = timeline["preprocess_end"]["wall_ns"]

        inference_started_ns = preprocess_end_ns
        graphs = getattr(self, "_cuda_graphs", None)
        prediction = graphs.forward(image_tensor) if graphs is not None else None
        if prediction is None:
            prediction = predictor.inference(image_tensor)
        mark("inference_end")
        inference_end_ns = timeline["inference_end"]["wall_ns"]
        if isinstance(prediction, (list, tuple)):
            if len(prediction) != 1:
                return None
            prediction = prediction[0]
        if not isinstance(prediction, torch.Tensor) or prediction.ndim != 3 or prediction.shape[-1] != 6:
            return None

        postprocess_started_ns = inference_end_ns
        from pipeline.production.tensorrt_graph import copy_to_reusable_cpu

        self._prepared_output_cpu, rows_by_frame = copy_to_reusable_cpu(
            prediction.detach(),
            getattr(self, "_prepared_output_cpu", None),
        )
        results: list[SimpleNamespace] = []
        for frame, rows in zip(model_frames, rows_by_frame, strict=True):
            people, auxiliary = split_prepared_end2end_rows(
                rows,
                confidence=self.confidence,
                person_confidence=float(
                    getattr(self, "tracking_confidence", self.confidence)
                ),
                person_iou=self.detector_iou,
            )
            compact = np.asarray(people, dtype=np.float32)
            results.append(
                SimpleNamespace(
                    boxes=Boxes(compact, orig_shape=frame.shape[:2]),
                    keypoints=None,
                    names={0: PERSON_CLASS_NAME},
                    auxiliary_rows=np.asarray(auxiliary, dtype=np.float32),
                    speed={},
                )
            )
        mark("postprocess_end")
        postprocess_end_ns = timeline["postprocess_end"]["wall_ns"]
        preprocess_ms = (preprocess_end_ns - preprocess_started_ns) / 1_000_000.0
        inference_ms = (inference_end_ns - inference_started_ns) / 1_000_000.0
        postprocess_ms = (postprocess_end_ns - postprocess_started_ns) / 1_000_000.0
        self.last_predict_ms = (postprocess_end_ns - predict_started_ns) / 1_000_000.0
        # These are caller-wall buckets. The production CUDA-graph runner uses
        # an async TensorRT launch internally, then synchronizes its private
        # stream before returning. Any queued GPU input conversion therefore
        # lands in this inference bucket without an extra diagnostic barrier.
        self.last_predict_breakdown_ms = {
            "preprocess": preprocess_ms,
            "inference": inference_ms,
            "postprocess": postprocess_ms,
        }
        self.last_predict_timeline = timeline
        return results

    def predict_prepared_frames(self, model_frames: list[np.ndarray]) -> list[Any]:
        """Run the canonical detector seam on already-prepared equal-shape frames."""
        if not model_frames:
            return []
        shape = tuple(int(value) for value in model_frames[0].shape[:2])
        if any(tuple(int(value) for value in frame.shape[:2]) != shape for frame in model_frames):
            raise ValueError("prepared detector frames must share one batch shape")
        results = self._predict_prepared_end2end(model_frames)
        if results is not None:
            return results
        predict_kwargs = self._predict_kwargs(imgsz=shape)
        self.last_predict_timeline = None
        predict_started = time.perf_counter()
        results = self.model.predict(model_frames, **predict_kwargs)
        self.last_predict_ms = (time.perf_counter() - predict_started) * 1000.0
        speed = getattr(results[0], "speed", None) if results else None
        batch_size = len(results)
        self.last_predict_breakdown_ms = {
            name: float(speed.get(name, 0.0)) * batch_size
            for name in ("preprocess", "inference", "postprocess")
            if isinstance(speed, dict) and speed.get(name) is not None
        }
        return self._compact_detect_results(results, model_frames)

    def track_frames(
        self,
        frames: list[np.ndarray],
        stream_indices: list[int] | None = None,
        *,
        detector_frames: list[np.ndarray] | None = None,
        suppress_detections: bool = False,
        saved_detections: list[list[list[float]]] | None = None,
        detections_ready_callback: Callable[[list[Any]], None] | None = None,
    ) -> list[BatchedTrackResult]:
        """Run the canonical detector/tracker adapter on one batch.

        ``suppress_detections`` is a benchmark-only dropout hook. The
        detector still processes the decoded frame, but its detections are
        withheld from the tracker for that call. ``saved_detections`` is the
        paired benchmark hook: it feeds compact boxes captured from an earlier
        canonical detector pass while keeping the decoded frame available to
        appearance-aware association. Production callers leave both unset.
        """
        self.last_prepared_model_input = None
        if not frames:
            return []
        if stream_indices is None:
            stream_indices = list(range(len(frames)))
        if len(stream_indices) != len(frames):
            raise ValueError("stream_indices must match frames length")
        if saved_detections is not None and len(saved_detections) != len(frames):
            raise ValueError("saved_detections must match frames length")
        if detector_frames is not None and len(detector_frames) != len(frames):
            raise ValueError("detector_frames must match frames length")
        detector_imgszs = (
            [
                tuple(int(value) for value in frame.shape[:2])
                for frame in detector_frames
            ]
            if detector_frames is not None
            else [
                detector_imgsz_for_shape(frame.shape, self.detector_max_side)
                for frame in frames
            ]
        )
        batch_imgsz = common_detector_imgsz(detector_imgszs)
        # A mixed 4:3 + 16:9 pair at max_side=800 needs only 608x800,
        # rather than falling back to an unnecessarily square 800x800.
        predict_kwargs = self._predict_kwargs(imgsz=batch_imgsz)
        use_prepared_detector_frames = bool(
            saved_detections is None
            and detector_frames is not None
            and batch_imgsz is not None
            and all(tuple(frame.shape[:2]) == tuple(batch_imgsz) for frame in detector_frames)
        )
        model_frames = detector_frames if use_prepared_detector_frames else frames
        if saved_detections is None:
            if use_prepared_detector_frames:
                results = self.predict_prepared_frames(model_frames)
            else:
                self.last_predict_timeline = None
                predict_started = time.perf_counter()
                results = self.model.predict(model_frames, **predict_kwargs)
                self.last_predict_ms = (time.perf_counter() - predict_started) * 1000.0
                # Ultralytics reports each component per image and repeats the same
                # speed dictionary on every result. Convert it back to batch time so
                # it can be compared directly with the outer prediction measurement.
                speed = getattr(results[0], "speed", None) if results else None
                batch_size = len(results)
                self.last_predict_breakdown_ms = {
                    name: float(speed.get(name, 0.0)) * batch_size
                    for name in ("preprocess", "inference", "postprocess")
                    if isinstance(speed, dict) and speed.get(name) is not None
                }
                results = self._compact_detect_results(results, model_frames)
        else:
            from ultralytics.engine.results import Boxes

            results = [
                SimpleNamespace(
                    boxes=Boxes(
                        torch.as_tensor(records, dtype=torch.float32).reshape(-1, 6),
                        orig_shape=frame.shape[:2],
                    ),
                    keypoints=None,
                    names={0: PERSON_CLASS_NAME},
                    speed={},
                )
                for frame, records in zip(frames, saved_detections, strict=True)
            ]
            self.last_predict_ms = 0.0
            self.last_predict_breakdown_ms = {}
            self.last_predict_timeline = None
        if detections_ready_callback is not None:
            detections_ready_callback(results)
        output_decode_ms = 0.0
        tracking_ms = 0.0
        tracking_ms_by_stream: list[float] = []
        detection_counts: list[int] = []
        detection_records: list[list[list[float]]] = []
        tracker_state_counts: list[tuple[int, int]] = []
        output: list[BatchedTrackResult] = []
        for stream_index, frame, model_frame, result, detector_imgsz in zip(
            stream_indices,
            frames,
            model_frames,
            results,
            detector_imgszs,
            strict=True,
        ):
            tracker = self.trackers[min(int(stream_index), len(self.trackers) - 1)]
            decoded_boxes = None
            decoded_records: np.ndarray | None = None
            if len(result.boxes):
                # Decode the GPU Results box wrapper once. The same NumPy-backed
                # Boxes object is consumed by TrackTrack below; a second
                # ``cpu().numpy()`` here was an avoidable device/host copy on
                # every non-empty stream.
                decoded_boxes = result.boxes.cpu().numpy()
                raw_data = getattr(decoded_boxes, "data", decoded_boxes)
                if isinstance(raw_data, (np.ndarray, torch.Tensor)):
                    decoded_records = np.asarray(raw_data, dtype=np.float32).reshape(-1, 6)
                    if bool(getattr(self, "forensic_trace_enabled", False)):
                        records = decoded_records.copy()
                        if use_prepared_detector_frames:
                            detector_shape = tuple(int(value) for value in model_frame.shape[:2])
                            original_shape = tuple(int(value) for value in frame.shape[:2])
                            for record in records:
                                record[:4] = detector_to_original_xyxy(
                                    record[:4], detector_shape, original_shape
                                )
                        detection_records.append(records.tolist())
                    else:
                        detection_records.append([])
                else:
                    # Test doubles and alternate tracker wrappers may expose
                    # only the object consumed by the tracker, not numeric box
                    # storage. Saved-detection replay is unavailable for those
                    # synthetic results, but normal tracking remains valid.
                    detection_records.append([])
            else:
                detection_records.append([])
                decoded_records = np.empty((0, 6), dtype=np.float32)
            detection_count = 0 if suppress_detections else len(result.boxes)
            detection_counts.append(detection_count)
            empty_scene = detection_count == 0
            has_live_state = self._tracker_has_live_state(tracker)
            stream_tracking_ms = 0.0
            if empty_scene and not has_live_state:
                # An empty update is useful only while the tracker has a tracked or
                # lost object to age. Avoid the CPU transfer and tracker machinery
                # for the common empty-scene case.
                tracked = np.empty((0, 7), dtype=np.float32)
                pose_data = None
            else:
                if suppress_detections:
                    # Keep Ultralytics' Boxes wrapper because the tracker reads
                    # conf/cls attributes even when
                    # the underlying tensor has zero rows.
                    boxes = result.boxes[:0].cpu().numpy()
                    pose_data = None
                else:
                    decode_started = time.perf_counter()
                    # Tracking performs many tiny masks and slices. Keeping
                    # those operations as PyTorch CPU tensors costs roughly
                    # twice as much as NumPy on the Orin Nano for the common
                    # one-person case.
                    boxes = (
                        decoded_boxes
                        if decoded_boxes is not None
                        else result.boxes.cpu().numpy()
                    )
                    pose_data = self._pose_data(result)
                    if pose_data is not None and use_prepared_detector_frames:
                        pose_data = detector_to_original_points(
                            pose_data,
                            tuple(int(value) for value in model_frame.shape[:2]),
                            tuple(int(value) for value in frame.shape[:2]),
                        )
                    output_decode_ms += (time.perf_counter() - decode_started) * 1000.0
                if len(boxes) == 0 and not self._tracker_has_live_state(tracker):
                    tracked = np.empty((0, 7), dtype=np.float32)
                else:
                    tracking_started = time.perf_counter()
                    tracked = self._update_tracker(tracker, boxes, model_frame)
                    stream_tracking_ms = (time.perf_counter() - tracking_started) * 1000.0
                    tracking_ms += stream_tracking_ms
            tracking_ms_by_stream.append(stream_tracking_ms)
            tracked_stracks = tuple(getattr(tracker, "tracked_stracks", ()) or ())
            lost_stracks = tuple(getattr(tracker, "lost_stracks", ()) or ())
            tracker_state_counts.append((len(tracked_stracks), len(lost_stracks)))
            active_track_state = {
                int(t.track_id): t
                for t in tracked_stracks
                if getattr(t, "is_activated", True)
            }
            tracker_active_ids = tuple(sorted(active_track_state))
            tracker_lost_ids = tuple(
                sorted(
                    int(t.track_id)
                    for t in lost_stracks
                    if isinstance(getattr(t, "track_id", None), (int, np.integer))
                )
            )
            person_tracks: list[PersonTrack] = []
            auxiliary_detections: list[AuxiliaryDetection] = []
            for auxiliary_row in np.asarray(
                getattr(result, "auxiliary_rows", np.empty((0, 6), dtype=np.float32)),
                dtype=np.float32,
            ).reshape(-1, 6):
                ax1, ay1, ax2, ay2, auxiliary_score, auxiliary_class = auxiliary_row
                if use_prepared_detector_frames:
                    ax1, ay1, ax2, ay2 = detector_to_original_xyxy(
                        (ax1, ay1, ax2, ay2),
                        tuple(int(value) for value in model_frame.shape[:2]),
                        tuple(int(value) for value in frame.shape[:2]),
                    )
                class_index = int(auxiliary_class)
                class_name = AUXILIARY_DISPLAY_CLASSES.get(class_index)
                if class_name is None:
                    continue
                auxiliary_detections.append(
                    AuxiliaryDetection(
                        bbox=(
                            int(round(ax1)),
                            int(round(ay1)),
                            int(round(ax2)),
                            int(round(ay2)),
                        ),
                        confidence=float(auxiliary_score),
                        class_id=class_index,
                        class_name=class_name,
                    )
                )
            for row in tracked:
                x1, y1, x2, y2, track_id, score, class_id = row[:7]
                if active_track_state and int(track_id) not in active_track_state:
                    continue
                class_index = int(class_id)
                class_name = self._class_name(result.names, class_index)
                if class_name != PERSON_CLASS_NAME:
                    continue
                if use_prepared_detector_frames:
                    x1, y1, x2, y2 = detector_to_original_xyxy(
                        (x1, y1, x2, y2),
                        tuple(int(value) for value in model_frame.shape[:2]),
                        tuple(int(value) for value in frame.shape[:2]),
                    )
                bbox = (
                    int(round(x1)),
                    int(round(y1)),
                    int(round(x2)),
                    int(round(y2)),
                )
                pose_keypoints = self._pose_for_tracked_row(row, pose_data)
                tracker_state = active_track_state.get(int(track_id))
                person_tracks.append(
                    PersonTrack(
                        track_id=int(track_id),
                        bbox=bbox,
                        confidence=float(score),
                        class_id=class_index,
                        class_name=class_name,
                        pose_keypoints=pose_keypoints,
                        pose_direction=(
                            None
                            if pose_keypoints is None
                            else estimate_pose_direction(pose_keypoints, bbox)
                        ),
                        association_stage=(
                            None
                            if tracker_state is None
                            else getattr(tracker_state, "association_stage", None)
                        ),
                        association_cost=(
                            None
                            if tracker_state is None
                            or getattr(tracker_state, "association_cost", None) is None
                            else float(tracker_state.association_cost)
                        ),
                        association_margin=(
                            None
                            if tracker_state is None
                            or getattr(tracker_state, "association_margin", None) is None
                            else float(tracker_state.association_margin)
                        ),
                        association_reciprocal=(
                            None
                            if tracker_state is None
                            or getattr(tracker_state, "association_reciprocal", None) is None
                            else bool(tracker_state.association_reciprocal)
                        ),
                    )
                )
            output.append(
                BatchedTrackResult(
                    person_tracks=person_tracks,
                    detector_imgsz=detector_imgsz,
                    auxiliary_detections=tuple(auxiliary_detections),
                    tracker_active_ids=tracker_active_ids,
                    tracker_lost_ids=tracker_lost_ids,
                    detection_rows=decoded_records,
                    detection_frame_shape=(
                        tuple(int(value) for value in model_frame.shape[:2])
                        if use_prepared_detector_frames else None
                    ),
                )
            )
        self.last_pose_decode_ms = output_decode_ms
        self.last_tracking_ms = tracking_ms
        self.last_tracking_ms_by_stream = tuple(tracking_ms_by_stream)
        self.last_detection_counts = tuple(detection_counts)
        self.last_detection_records = tuple(detection_records)
        self.last_tracker_state_counts = tuple(tracker_state_counts)
        return output

    def _pose_data(self, result: object) -> np.ndarray | None:
        if getattr(self, "task", "detect") != "pose":
            return None
        keypoints = getattr(result, "keypoints", None)
        data = getattr(keypoints, "data", None)
        if data is None:
            return None
        return np.asarray(data.detach().cpu().numpy(), dtype=np.float32)

    @staticmethod
    def _pose_for_tracked_row(
        row: np.ndarray,
        pose_data: np.ndarray | None,
    ) -> PoseKeypoints | None:
        if pose_data is None or len(row) < 8:
            return None
        detection_index = int(round(float(row[7])))
        if not 0 <= detection_index < len(pose_data):
            return None
        points = pose_data[detection_index]
        if points.ndim != 2 or points.shape[1] < 2:
            return None
        return tuple(
            (
                float(point[0]),
                float(point[1]),
                float(point[2]) if len(point) >= 3 else 1.0,
            )
            for point in points
        )

    @staticmethod
    def _tracker_has_live_state(tracker: object) -> bool:
        return bool(
            getattr(tracker, "tracked_stracks", ())
            or getattr(tracker, "lost_stracks", ())
        )

    def reset(self) -> None:
        for tracker in self.trackers:
            tracker.reset()

    def _class_name(self, names: object, class_id: int | None) -> str | None:
        if class_id is None or names is None:
            return None
        if isinstance(names, dict):
            value = names.get(class_id)
            return str(value) if value is not None else None
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return None
