from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any, Callable

import numpy as np
import torch

from pipeline.detection.prepare import (
    PERSON_CLASS_NAME,
    detector_imgsz_for_shape,
    detector_to_original_points,
    detector_to_original_xyxy,
    detector_to_original_xyxy_batch,
    warmup_tensorrt_detector,
)
from pipeline.pose.body_pose import PoseKeypoints, estimate_pose_direction
from pipeline.runtime.timing_trace import stage_marker
from pipeline.runtime.config import DEFAULT_DETECTOR_NMS
from pipeline.runtime.types import PersonTrack


AUXILIARY_DISPLAY_CLASSES = {
    62: "tv",
    63: "laptop",
    67: "cell phone",
}


@dataclass(slots=True)
class PreparedDetectorPrefetch:
    model_frames: tuple[np.ndarray, ...]
    model_input: torch.Tensor
    pending_forward: Any
    started_ns: int
    preprocess_ms: float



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
        ordered = people[order]
        area = np.prod(np.maximum(ordered[:, 2:4] - ordered[:, :2], 0), axis=1)
        top_left = np.maximum(ordered[:, None, :2], ordered[None, :, :2])
        bottom_right = np.minimum(ordered[:, None, 2:4], ordered[None, :, 2:4])
        intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=2)
        iou = intersection / np.maximum(
            area[:, None] + area[None, :] - intersection, 1e-7
        )
        alive = np.ones(len(order), dtype=bool)
        keep: list[int] = []
        for position in range(len(order)):
            if not alive[position]:
                continue
            keep.append(int(order[position]))
            alive[position + 1 :] &= iou[position, position + 1 :] <= person_iou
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
        self._native_row_filter = None
        if self.tracker_backend == "native" and self.task == "detect":
            from pipeline.tracking.native_tracktrack import (
                NativeDetectorRowFilter,
            )

            self._native_row_filter = NativeDetectorRowFilter()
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
        from pipeline.runtime.tensorrt_graph import YoloCudaGraphs

        self._cuda_graphs = YoloCudaGraphs.for_backend(
            getattr(getattr(self.model, "predictor", None), "model", None),
            capture_bgr=True,
        )
    def set_forensic_trace(self, enabled: bool) -> None:
        self.forensic_trace_enabled = bool(enabled)

    def close(self) -> None:
        for tracker in tuple(getattr(self, "trackers", ()) or ()):
            close = getattr(tracker, "close", None)
            if callable(close):
                close()

    def _configure_tracker(self) -> None:
        if str(self._tracker_cfg.tracker_type).strip().lower() != "tracktrack":
            raise ValueError(
                "Production tracking requires TrackTrack; "
                "use pipeline/tracking/benchmark for comparisons"
            )
        if bool(getattr(self._tracker_cfg, "with_reid", False)):
            raise ValueError("Production TrackTrack must keep body ReID disabled")
        if str(getattr(self._tracker_cfg, "gmc_method", "none")).strip().lower() != "none":
            raise ValueError("Production TrackTrack must keep GMC disabled for fixed cameras")
        self.tracker_type = "tracktrack"
        if bool(getattr(self._tracker_cfg, "native_core", False)):
            from pipeline.tracking.native_tracktrack import NativeTrackTrack

            self._tracker_type = NativeTrackTrack
            self.tracker_backend = "native"
        else:
            from ultralytics.trackers.track_tracker import TRACKTRACK

            self._tracker_type = TRACKTRACK
            self.tracker_backend = "python"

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
            predict_kwargs["nms"] = DEFAULT_DETECTOR_NMS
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
            "native_core",
        )
        settings = {
            name: getattr(self._tracker_cfg, name)
            for name in names
            if hasattr(self._tracker_cfg, name)
        }
        return settings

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
        """Stage camera pixels; graph-owned conversion runs with detector inference."""

        batch_size = len(model_frames)
        height, width = tuple(int(value) for value in model_frames[0].shape[:2])
        input_dtype = torch.float16 if fp16 else torch.float32
        key = (batch_size, height, width, str(device), input_dtype)
        if getattr(self, "_prepared_input_key", None) != key:
            graph_input = graph_bgr = None
            graphs = getattr(self, "_cuda_graphs", None)
            if graphs is not None:
                shape = (batch_size, 3, height, width)
                graph_input = graphs.input_buffer(shape, dtype=input_dtype)
                bgr_buffer = getattr(graphs, "bgr_input_buffer", None)
                if graph_input is not None and bgr_buffer is not None:
                    graph_bgr = bgr_buffer(shape, dtype=input_dtype)
            self._prepared_cuda_uint8 = graph_bgr if graph_bgr is not None else torch.empty(
                (batch_size, height, width, 3), dtype=torch.uint8, device=device,
            )
            device_type = torch.device(device).type if device is not None else "cpu"
            self._prepared_host_uint8 = (
                torch.empty(
                    (batch_size, height, width, 3),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                if device_type == "cuda"
                else None
            )
            self._prepared_host_numpy = (
                self._prepared_host_uint8.numpy()
                if self._prepared_host_uint8 is not None
                else None
            )
            self._prepared_cuda_rgb = None if graph_bgr is not None else torch.empty(
                (batch_size, 3, height, width), dtype=torch.uint8, device=device,
            )
            self._prepared_rgb_index = None if graph_bgr is not None else torch.tensor(
                [2, 1, 0], dtype=torch.long, device=device,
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
            self._prepared_input_key = key

        cuda_input = self._prepared_cuda_input
        assert cuda_input is not None

        cuda_uint8 = self._prepared_cuda_uint8
        cuda_rgb = self._prepared_cuda_rgb
        rgb_index = self._prepared_rgb_index
        host_uint8 = self._prepared_host_uint8
        host_numpy = self._prepared_host_numpy

        # The two camera frames are already detector-sized and independently
        # owned for this model batch. CUDA uses one reusable pinned B2 staging
        # buffer so the driver does not stage two pageable uploads itself.
        if host_uint8 is not None and host_numpy is not None:
            for index, frame in enumerate(model_frames):
                np.copyto(host_numpy[index], frame)
            cuda_uint8.copy_(host_uint8, non_blocking=True)
        else:
            for index, frame in enumerate(model_frames):
                cuda_uint8[index].copy_(torch.from_numpy(frame), non_blocking=True)
        if cuda_rgb is None:
            # The detector graph converts this raw buffer before inference.
            # Its normalized output remains the same tensor borrowed by pose.
            return cuda_input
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
        rows_by_frame = self._prepared_end2end_output_rows(prediction)
        if rows_by_frame is None:
            return None

        postprocess_started_ns = inference_end_ns
        mark("output_copy_end")
        results = self._prepared_end2end_results(model_frames, rows_by_frame)
        mark("postprocess_end")
        postprocess_end_ns = timeline["postprocess_end"]["wall_ns"]
        output_copy_ms = (timeline["output_copy_end"]["wall_ns"] - postprocess_started_ns) / 1_000_000.0
        rows_decode_ms = (postprocess_end_ns - timeline["output_copy_end"]["wall_ns"]) / 1_000_000.0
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
            "output_copy": output_copy_ms,
            "rows_decode": rows_decode_ms,
        }
        self.last_predict_timeline = timeline
        return results

    def _prepared_end2end_output_rows(
        self,
        prediction: Any,
    ) -> np.ndarray | None:
        """Copy one qualified end-to-end detector output to reusable CPU rows."""
        if isinstance(prediction, (list, tuple)):
            if len(prediction) != 1:
                return None
            prediction = prediction[0]
        if (
            not isinstance(prediction, torch.Tensor)
            or prediction.ndim != 3
            or prediction.shape[-1] != 6
        ):
            return None
        from pipeline.runtime.tensorrt_graph import copy_to_reusable_cpu

        self._prepared_output_cpu, rows_by_frame = copy_to_reusable_cpu(
            prediction.detach(),
            getattr(self, "_prepared_output_cpu", None),
        )
        return rows_by_frame

    def _prepared_end2end_results(
        self,
        model_frames: list[np.ndarray] | tuple[np.ndarray, ...],
        rows_by_frame: np.ndarray,
    ) -> list[SimpleNamespace]:
        """Decode copied detector rows through the canonical production filter."""
        results: list[SimpleNamespace] = []
        native_row_filter = getattr(self, "_native_row_filter", None)
        for frame, rows in zip(model_frames, rows_by_frame, strict=True):
            if native_row_filter is not None:
                people, auxiliary = native_row_filter.filter(
                    rows,
                    confidence=self.confidence,
                    person_confidence=float(
                        getattr(self, "tracking_confidence", self.confidence)
                    ),
                    person_iou=self.detector_iou,
                )
                compact: Any = people
            else:
                from ultralytics.engine.results import Boxes

                people, auxiliary = split_prepared_end2end_rows(
                    rows,
                    confidence=self.confidence,
                    person_confidence=float(
                        getattr(self, "tracking_confidence", self.confidence)
                    ),
                    person_iou=self.detector_iou,
                )
                compact = Boxes(
                    np.asarray(people, dtype=np.float32),
                    orig_shape=frame.shape[:2],
                )
            results.append(
                SimpleNamespace(
                    boxes=compact,
                    keypoints=None,
                    names={0: PERSON_CLASS_NAME},
                    auxiliary_rows=np.asarray(auxiliary, dtype=np.float32),
                    speed={},
                )
            )
        return results

    def prelaunch_prepared_frames(
        self, model_frames: list[np.ndarray]
    ) -> PreparedDetectorPrefetch | None:
        """Launch the qualified prepared detector graph without waiting.

        This is intentionally narrower than ``predict_prepared_frames``: if the
        exact production CUDA-graph path is unavailable, callers simply skip
        speculation and retain the synchronous path.
        """
        if not model_frames:
            return None
        shape = tuple(int(value) for value in model_frames[0].shape[:2])
        if any(tuple(int(value) for value in frame.shape[:2]) != shape for frame in model_frames):
            return None
        predictor = getattr(self.model, "predictor", None)
        backend = getattr(predictor, "model", None)
        graphs = getattr(self, "_cuda_graphs", None)
        if (
            self.task != "detect"
            or predictor is None
            or backend is None
            or graphs is None
            or not bool(getattr(backend, "end2end", False))
            or any(
                frame.ndim != 3
                or frame.shape[0] % 32 != 0
                or frame.shape[1] % 32 != 0
                for frame in model_frames
            )
        ):
            return None
        started_ns = time.perf_counter_ns()
        image_tensor = self._prepared_end2end_input(
            model_frames,
            device=getattr(predictor, "device", None),
            fp16=bool(getattr(backend, "fp16", False)),
        )
        self.last_prepared_model_input = image_tensor
        preprocess_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        pending = graphs.launch(image_tensor)
        if pending is None:
            return None
        return PreparedDetectorPrefetch(
            model_frames=tuple(model_frames),
            model_input=image_tensor,
            pending_forward=pending,
            started_ns=started_ns,
            preprocess_ms=preprocess_ms,
        )

    def finish_prelaunched_frames(
        self, prefetch: PreparedDetectorPrefetch
    ) -> list[Any]:
        """Finish one speculative detector graph and decode its exact outputs."""
        graphs = getattr(self, "_cuda_graphs", None)
        if graphs is None:
            raise RuntimeError("prepared detector prefetch lost its CUDA graph owner")
        finish_started = time.perf_counter_ns()
        prediction = graphs.finish(prefetch.pending_forward)
        self.last_prepared_model_input = prefetch.model_input
        rows_by_frame = self._prepared_end2end_output_rows(prediction)
        if rows_by_frame is None:
            raise RuntimeError("prepared detector graph returned unexpected shape")
        results = self._prepared_end2end_results(
            prefetch.model_frames,
            rows_by_frame,
        )
        finalize_ms = (time.perf_counter_ns() - finish_started) / 1_000_000.0
        self.last_predict_ms = prefetch.preprocess_ms + finalize_ms
        self.last_predict_breakdown_ms = {
            "preprocess": prefetch.preprocess_ms,
            "inference": finalize_ms,
            "postprocess": 0.0,
        }
        self.last_predict_timeline = None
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
        detections_ready_callback: Callable[[list[Any]], None] | None = None,
        detector_results: list[Any] | None = None,
    ) -> list[BatchedTrackResult]:
        """Run person detection and tracking on one prepared camera batch."""
        if detector_results is None:
            self.last_prepared_model_input = None
        if not frames:
            return []
        if stream_indices is None:
            stream_indices = list(range(len(frames)))
        if len(stream_indices) != len(frames):
            raise ValueError("stream_indices must match frames length")
        if detector_frames is not None and len(detector_frames) != len(frames):
            raise ValueError("detector_frames must match frames length")
        if detector_results is not None and len(detector_results) != len(frames):
            raise ValueError("detector_results must match frames length")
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
            detector_frames is not None
            and batch_imgsz is not None
            and all(tuple(frame.shape[:2]) == tuple(batch_imgsz) for frame in detector_frames)
        )
        model_frames = detector_frames if use_prepared_detector_frames else frames
        if detector_results is not None:
            if not use_prepared_detector_frames:
                raise ValueError("prefetched detector results require prepared detector frames")
            results = detector_results
        elif use_prepared_detector_frames:
            results = self.predict_prepared_frames(model_frames)
        else:
            self.last_predict_timeline = None
            predict_started = time.perf_counter()
            results = self.model.predict(model_frames, **predict_kwargs)
            self.last_predict_ms = (time.perf_counter() - predict_started) * 1000.0
            # Ultralytics repeats per-image timing in each result. Convert it
            # to batch time for comparison with the outer measurement.
            speed = getattr(results[0], "speed", None) if results else None
            batch_size = len(results)
            self.last_predict_breakdown_ms = {
                name: float(speed.get(name, 0.0)) * batch_size
                for name in ("preprocess", "inference", "postprocess")
                if isinstance(speed, dict) and speed.get(name) is not None
            }
            results = self._compact_detect_results(results, model_frames)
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
            projection_detector_shape = (
                tuple(int(value) for value in detector_imgsz)
                if use_prepared_detector_frames
                else None
            )
            projection_original_shape = (
                tuple(int(value) for value in frame.shape[:2])
                if use_prepared_detector_frames
                else None
            )
            decoded_boxes = None
            decoded_records: np.ndarray | None = None
            if len(result.boxes):
                # Decode the GPU Results box wrapper once. The same NumPy-backed
                # Boxes object is consumed by TrackTrack below; a second
                # ``cpu().numpy()`` here was an avoidable device/host copy on
                # every non-empty stream.
                decoded_boxes = (
                    result.boxes
                    if isinstance(result.boxes, np.ndarray)
                    else result.boxes.cpu().numpy()
                )
                # NumPy arrays expose .data as a memoryview. That is not the
                # Ultralytics Boxes tensor payload and must not be unwrapped.
                # Keep the native-track fast path as the actual float32 row
                # array so downstream bottom-contact/recording evidence sees
                # the same detector rows as the Boxes path.
                raw_data = (
                    decoded_boxes
                    if isinstance(decoded_boxes, np.ndarray)
                    else getattr(decoded_boxes, "data", decoded_boxes)
                )
                if isinstance(raw_data, (np.ndarray, torch.Tensor)):
                    decoded_records = np.asarray(raw_data, dtype=np.float32).reshape(-1, 6)
                    if bool(getattr(self, "forensic_trace_enabled", False)):
                        records = decoded_records.copy()
                        if use_prepared_detector_frames:
                            assert projection_detector_shape is not None
                            assert projection_original_shape is not None
                            for record in records:
                                record[:4] = detector_to_original_xyxy(
                                    record[:4],
                                    projection_detector_shape,
                                    projection_original_shape,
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
            detection_count = len(result.boxes)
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
                decode_started = time.perf_counter()
                # Keep the tracker's small masks and slices in NumPy; CPU
                # PyTorch tensors cost roughly twice as much on this Jetson.
                boxes = (
                    decoded_boxes
                    if decoded_boxes is not None
                    else (
                        result.boxes
                        if isinstance(result.boxes, np.ndarray)
                        else result.boxes.cpu().numpy()
                    )
                )
                pose_data = self._pose_data(result)
                if pose_data is not None and use_prepared_detector_frames:
                    assert projection_detector_shape is not None
                    assert projection_original_shape is not None
                    pose_data = detector_to_original_points(
                        pose_data,
                        projection_detector_shape,
                        projection_original_shape,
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
                        projection_detector_shape,
                        projection_original_shape,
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
            restored_tracked_boxes = (
                detector_to_original_xyxy_batch(
                    tracked[:, :4],
                    projection_detector_shape,
                    projection_original_shape,
                )
                if use_prepared_detector_frames and len(tracked) >= 6
                else None
            )
            for tracked_index, row in enumerate(tracked):
                x1, y1, x2, y2, track_id, score, class_id = row[:7]
                if active_track_state and int(track_id) not in active_track_state:
                    continue
                class_index = int(class_id)
                class_name = self._class_name(result.names, class_index)
                if class_name != PERSON_CLASS_NAME:
                    continue
                if restored_tracked_boxes is not None:
                    x1, y1, x2, y2 = restored_tracked_boxes[tracked_index]
                elif use_prepared_detector_frames:
                    x1, y1, x2, y2 = detector_to_original_xyxy(
                        (x1, y1, x2, y2),
                        projection_detector_shape,
                        projection_original_shape,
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
                        tuple(int(value) for value in detector_imgsz)
                        if use_prepared_detector_frames
                        else None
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
