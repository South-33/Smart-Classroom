from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .ultralytics_batched import BatchedTrackResult, UltralyticsBatchedByteTracker
from .ultralytics_tracker import detector_to_original_xyxy
from .body_pose import PoseKeypoints, estimate_pose_direction
from ..timing_trace import stage_marker
from ..types import PersonTrack


@dataclass(slots=True)
class _PoseCacheEntry:
    pair_index: int
    bbox: tuple[float, float, float, float]
    keypoints: PoseKeypoints


RTMPOSE_CUDA_GRAPH_BATCHES = (1, 2, 4, 8)
RTMPOSE_KEYPOINT_COUNT = 17
RTMPOSE_PREPROCESS_WORKERS = 4


@dataclass(slots=True)
class _CudaGraphState:
    host_input: np.ndarray
    input_ort: Any
    output_orts: tuple[Any, Any]
    binding: Any
    run_options: Any


class RTMPoseCudaRunner:
    """Minimal RTMPose SimCC ONNX Runtime CUDA runner.

    The preprocessing/decoding matches the released MMPose/RTMLib 256x192
    top-down contract. Same-tick crops use eagerly captured B1/B2/B4/B8 CUDA
    graphs and greedily chunk larger groups without dropping work. Crops always
    come from the original decoded camera frame.
    """

    backend_name = "rtmpose_topdown"

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: tuple[int, int] = (192, 256),
        padding: float = 1.25,
        simcc_split_ratio: float = 2.0,
    ) -> None:
        import onnxruntime as ort

        self.ort = ort
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.padding = float(padding)
        self.simcc_split_ratio = float(simcc_split_ratio)
        self.mean = np.asarray((123.675, 116.28, 103.53), dtype=np.float32)
        self.std = np.asarray((58.395, 57.12, 57.375), dtype=np.float32)
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=[
                (
                    "CUDAExecutionProvider",
                    {"device_id": 0, "enable_cuda_graph": True},
                )
            ],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        output_keypoint_dim = self.session.get_outputs()[0].shape[1]
        if isinstance(output_keypoint_dim, int) and output_keypoint_dim != RTMPOSE_KEYPOINT_COUNT:
            raise RuntimeError(
                f"RTMPose output has {output_keypoint_dim} keypoints; expected {RTMPOSE_KEYPOINT_COUNT}"
            )
        self.keypoint_count = RTMPOSE_KEYPOINT_COUNT
        self._graphs: dict[int, _CudaGraphState] = {}
        self._preprocess_executor = ThreadPoolExecutor(
            max_workers=RTMPOSE_PREPROCESS_WORKERS,
            thread_name_prefix="RTMPosePrep",
        )
        self.forensic_trace_enabled = False
        self.last_timeline: dict[str, dict[str, object]] | None = None
        self.last_preprocess_worker_timelines: list[dict[str, dict[str, object]]] = []
        for batch_size in RTMPOSE_CUDA_GRAPH_BATCHES:
            self._graph(batch_size)

    def close(self) -> None:
        executor = self._preprocess_executor
        self._preprocess_executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        self._graphs.clear()

    @staticmethod
    def _batch_plan(count: int) -> tuple[int, ...]:
        remaining = max(0, int(count))
        batches: list[int] = []
        for batch_size in reversed(RTMPOSE_CUDA_GRAPH_BATCHES):
            while remaining >= batch_size:
                batches.append(batch_size)
                remaining -= batch_size
        return tuple(batches)

    def _graph(self, batch_size: int) -> _CudaGraphState:
        batch_size = int(batch_size)
        state = self._graphs.get(batch_size)
        if state is not None:
            return state
        if batch_size not in RTMPOSE_CUDA_GRAPH_BATCHES:
            raise ValueError(f"Unsupported RTMPose CUDA graph batch size: {batch_size}")
        width, height = self.input_size
        host_input = np.empty((batch_size, 3, height, width), dtype=np.float32)
        input_ort = self.ort.OrtValue.ortvalue_from_shape_and_type(
            host_input.shape, np.float32, "cuda", 0
        )
        output_orts = (
            self.ort.OrtValue.ortvalue_from_shape_and_type(
                [batch_size, self.keypoint_count, int(width * self.simcc_split_ratio)],
                np.float32,
                "cuda",
                0,
            ),
            self.ort.OrtValue.ortvalue_from_shape_and_type(
                [batch_size, self.keypoint_count, int(height * self.simcc_split_ratio)],
                np.float32,
                "cuda",
                0,
            ),
        )
        binding = self.session.io_binding()
        binding.bind_ortvalue_input(self.input_name, input_ort)
        for name, output in zip(self.output_names, output_orts, strict=True):
            binding.bind_ortvalue_output(name, output)
        run_options = self.ort.RunOptions()
        run_options.add_run_config_entry("gpu_graph_id", str(batch_size))
        host_input.fill(0.0)
        input_ort.update_inplace(host_input)
        self.session.run_with_iobinding(binding, run_options)
        self.session.run_with_iobinding(binding, run_options)
        state = _CudaGraphState(host_input, input_ort, output_orts, binding, run_options)
        self._graphs[batch_size] = state
        return state

    def _run_graph(self, state: _CudaGraphState) -> tuple[np.ndarray, np.ndarray]:
        state.input_ort.update_inplace(state.host_input)
        self.session.run_with_iobinding(state.binding, state.run_options)
        return state.output_orts[0].numpy(), state.output_orts[1].numpy()

    @staticmethod
    def _third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        direction = a - b
        return b + np.asarray((-direction[1], direction[0]), dtype=np.float32)

    def _preprocess(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = (float(value) for value in bbox)
        center = np.asarray(((x1 + x2) * 0.5, (y1 + y2) * 0.5), dtype=np.float32)
        scale = np.asarray(
            ((x2 - x1) * self.padding, (y2 - y1) * self.padding),
            dtype=np.float32,
        )
        width, height = self.input_size
        aspect_ratio = width / height
        box_width, box_height = float(scale[0]), float(scale[1])
        if box_width > box_height * aspect_ratio:
            scale[1] = box_width / aspect_ratio
        else:
            scale[0] = box_height * aspect_ratio

        src_direction = np.asarray((0.0, float(scale[0]) * -0.5), dtype=np.float32)
        dst_direction = np.asarray((0.0, float(width) * -0.5), dtype=np.float32)
        src = np.zeros((3, 2), dtype=np.float32)
        src[0] = center
        src[1] = center + src_direction
        src[2] = self._third_point(src[0], src[1])
        dst = np.zeros((3, 2), dtype=np.float32)
        dst[0] = (float(width) * 0.5, float(height) * 0.5)
        dst[1] = dst[0] + dst_direction
        dst[2] = self._third_point(dst[0], dst[1])
        matrix = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
        )
        crop = (crop.astype(np.float32) - self.mean) / self.std
        input_tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)
        return input_tensor, center, scale

    def _decode(
        self,
        simcc_x: np.ndarray,
        simcc_y: np.ndarray,
        center: np.ndarray,
        scale: np.ndarray,
    ) -> PoseKeypoints:
        keypoint_count = simcc_x.shape[0]
        x_flat = simcc_x.reshape(keypoint_count, -1)
        y_flat = simcc_y.reshape(keypoint_count, -1)
        x_locs = np.argmax(x_flat, axis=1).astype(np.float32)
        y_locs = np.argmax(y_flat, axis=1).astype(np.float32)
        scores = 0.5 * (np.max(x_flat, axis=1) + np.max(y_flat, axis=1))
        locations = np.stack((x_locs, y_locs), axis=-1) / self.simcc_split_ratio
        width, height = self.input_size
        locations[:, 0] = locations[:, 0] / float(width) * float(scale[0])
        locations[:, 1] = locations[:, 1] / float(height) * float(scale[1])
        locations += center - scale * 0.5
        return tuple(
            (float(point[0]), float(point[1]), float(score))
            for point, score in zip(locations, scores, strict=True)
        )

    def _preprocess_sample(
        self,
        sample: tuple[np.ndarray, tuple[float, float, float, float]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._preprocess(*sample)

    def _preprocess_sample_traced(
        self,
        sample: tuple[np.ndarray, tuple[float, float, float, float]],
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        dict[str, dict[str, object]],
    ]:
        timeline = {"start": stage_marker(scheduler_detail=True)}
        prepared = self._preprocess(*sample)
        timeline["end"] = stage_marker(scheduler_detail=True)
        return prepared, timeline

    def infer_many(
        self,
        samples: list[
            tuple[np.ndarray, tuple[float, float, float, float]]
        ],
    ) -> tuple[list[PoseKeypoints], float, float, float]:
        if not samples:
            self.last_timeline = None
            self.last_preprocess_worker_timelines = []
            return [], 0.0, 0.0, 0.0

        timeline: dict[str, dict[str, object]] | None = (
            {} if self.forensic_trace_enabled else None
        )

        def mark(name: str) -> None:
            if timeline is not None:
                timeline[name] = stage_marker(scheduler_detail=True)

        mark("pose_start")
        started = time.perf_counter()
        worker_timelines: list[dict[str, dict[str, object]]] = []
        if len(samples) == 1:
            if self.forensic_trace_enabled:
                item, item_timeline = self._preprocess_sample_traced(samples[0])
                prepared = [item]
                worker_timelines.append(item_timeline)
            else:
                prepared = [self._preprocess(*samples[0])]
        else:
            executor = self._preprocess_executor
            if executor is None:
                raise RuntimeError("RTMPose runner is closed")
            if self.forensic_trace_enabled:
                traced = list(executor.map(self._preprocess_sample_traced, samples))
                prepared = [item for item, _timeline in traced]
                worker_timelines = [item_timeline for _item, item_timeline in traced]
            else:
                prepared = list(executor.map(self._preprocess_sample, samples))
        self.last_preprocess_worker_timelines = worker_timelines
        preprocess_ms = (time.perf_counter() - started) * 1000.0
        mark("preprocess_end")

        keypoints: list[PoseKeypoints] = []
        inference_ms = 0.0
        postprocess_ms = 0.0
        offset = 0
        chunk_index = 0
        for batch_size in self._batch_plan(len(prepared)):
            chunk = prepared[offset : offset + batch_size]
            state = self._graph(batch_size)
            mark(f"chunk{chunk_index}_copy_start")
            for index, (input_tensor, _center, _scale) in enumerate(chunk):
                np.copyto(state.host_input[index], input_tensor[0])
            mark(f"chunk{chunk_index}_inference_start")
            started = time.perf_counter()
            simcc_x, simcc_y = self._run_graph(state)
            inference_ms += (time.perf_counter() - started) * 1000.0
            mark(f"chunk{chunk_index}_inference_end")

            started = time.perf_counter()
            for index, (_input, center, scale) in enumerate(chunk):
                keypoints.append(
                    self._decode(simcc_x[index], simcc_y[index], center, scale)
                )
            postprocess_ms += (time.perf_counter() - started) * 1000.0
            mark(f"chunk{chunk_index}_postprocess_end")
            offset += batch_size
            chunk_index += 1

        mark("pose_end")
        self.last_timeline = timeline
        return keypoints, preprocess_ms, inference_ms, postprocess_ms

INSIDE_POSE_BOTTOM_EDGE_RATIO = 0.99
POSE_GATE_NEIGHBOR_MARGIN_RATIO = 0.15
POSE_GATE_FRONT_TOP_BAND_RATIO = 0.25


class TopDownPoseTracker:
    """Detector/tracker adapter plus a gated top-down pose runner.

    Detection cadence and pose cadence remain configurable for experiments.
    Production runs both every pair. Only doorway-relevant ROIs are posed on
    gated streams; fresh poses are cached briefly for transient occlusion.
    """

    def __init__(
        self,
        base_tracker: UltralyticsBatchedByteTracker,
        *,
        pose_model: str | Path | None = None,
        pose_runner: Any | None = None,
        pose_input: tuple[int, int] = (192, 256),
        detect_every: int = 2,
        pose_schedule: str = "skip",
        pose_cache_frames: int = 2,
        adaptive_confirm: bool = True,
        pose_gate_floor_ratios: dict[int, float | None] | None = None,
    ) -> None:
        if getattr(base_tracker, "task", None) != "detect":
            raise ValueError("TopDownPoseTracker requires a detect-task base tracker")
        if detect_every < 1:
            raise ValueError("detect_every must be positive")
        if pose_schedule not in {"all", "skip"}:
            raise ValueError("pose_schedule must be 'all' or 'skip'")
        if pose_cache_frames < 0:
            raise ValueError("pose_cache_frames must be non-negative")
        self.base = base_tracker
        if pose_runner is not None and pose_model is not None:
            raise ValueError("provide pose_runner or pose_model, not both")
        if pose_runner is None:
            if pose_model is None:
                raise ValueError("pose_model is required when pose_runner is not provided")
            pose_runner = RTMPoseCudaRunner(pose_model, input_size=pose_input)
        self.pose = pose_runner
        self.pose_backend = str(getattr(self.pose, "backend_name", "rtmpose"))
        self.detect_every = int(detect_every)
        self.pose_schedule = pose_schedule
        self.pose_cache_frames = int(pose_cache_frames)
        self.adaptive_confirm = bool(adaptive_confirm)
        self.pose_gate_floor_ratios = {
            int(stream_index): None if ratio is None else float(ratio)
            for stream_index, ratio in (pose_gate_floor_ratios or {}).items()
        }
        if any(
            ratio is not None and not 0.0 < ratio <= 1.0
            for ratio in self.pose_gate_floor_ratios.values()
        ):
            raise ValueError("pose gate floor ratios must be within (0, 1]")
        self._pair_index = 0
        self._last_detect_pair: int | None = None
        self._force_detect = False
        self._pose_cache: dict[tuple[int, int], _PoseCacheEntry] = {}
        self.last_topdown_pose_preprocess_ms = 0.0
        self.last_topdown_pose_inference_ms = 0.0
        self.last_topdown_pose_postprocess_ms = 0.0
        self.last_topdown_pose_instances = 0
        self.last_topdown_pose_fresh_instances = 0
        self.last_topdown_pose_cached_instances = 0
        self.last_pose_timeline: dict[str, dict[str, object]] | None = None
        self.last_pose_preprocess_worker_timelines: list[
            dict[str, dict[str, object]]
        ] = []
        self._sync_metrics()

    def set_forensic_trace(self, enabled: bool) -> None:
        value = bool(enabled)
        self.base.forensic_trace_enabled = value
        self.pose.forensic_trace_enabled = value

    def close(self) -> None:
        self.pose.close()

    @property
    def trackers(self):
        return self.base.trackers

    @property
    def tracker_type(self) -> str:
        return self.base.tracker_type

    @property
    def frame_rates(self):
        return self.base.frame_rates

    @property
    def appearance_encoder(self):
        return self.base.appearance_encoder

    @property
    def detector_runtime(self) -> str:
        return self.base.detector_runtime

    @property
    def detector_runtime_artifact(self) -> str:
        return self.base.detector_runtime_artifact

    def set_frame_rates(self, frame_rates) -> None:
        self.base.set_frame_rates(frame_rates)

    @staticmethod
    def _tracker_rois(
        tracker: object,
        *,
        include_recent_lost: bool,
        detector_shape: tuple[int, int] | None = None,
        original_shape: tuple[int, int] | None = None,
    ) -> dict[int, tuple[tuple[float, float, float, float], float]]:
        current_frame = int(getattr(tracker, "frame_id", 0))
        output: dict[int, tuple[tuple[float, float, float, float], float]] = {}
        for track in getattr(tracker, "tracked_stracks", ()):
            if not bool(getattr(track, "is_activated", True)):
                continue
            age = current_frame - int(getattr(track, "frame_id", current_frame))
            if age > 1:
                continue
            box = np.asarray(getattr(track, "xyxy"), dtype=np.float32).reshape(-1)[:4]
            box_tuple = tuple(float(value) for value in box)
            if detector_shape is not None and original_shape is not None:
                box_tuple = detector_to_original_xyxy(box_tuple, detector_shape, original_shape)
            output[int(track.track_id)] = (
                box_tuple,
                float(getattr(track, "score", 0.0)),
            )
        if include_recent_lost:
            for track in getattr(tracker, "lost_stracks", ()):
                if not bool(getattr(track, "is_activated", True)):
                    continue
                if current_frame - int(getattr(track, "end_frame", current_frame)) > 1:
                    continue
                track_id = int(track.track_id)
                if track_id in output:
                    continue
                box = np.asarray(getattr(track, "xyxy"), dtype=np.float32).reshape(-1)[:4]
                box_tuple = tuple(float(value) for value in box)
                if detector_shape is not None and original_shape is not None:
                    box_tuple = detector_to_original_xyxy(box_tuple, detector_shape, original_shape)
                output[track_id] = (
                    box_tuple,
                    float(getattr(track, "score", 0.0)),
                )
        return output

    def _pose_eligible_track_ids(
        self,
        stream_index: int,
        frame: np.ndarray,
        rois: dict[int, tuple[tuple[float, float, float, float], float]],
    ) -> set[int]:
        """Pose bottom-edge tracks plus direct rear people touching their top quarter."""
        ratio = self.pose_gate_floor_ratios.get(int(stream_index))
        if ratio is None:
            return set(rois)
        if not rois:
            return set()

        height = float(frame.shape[0])
        floor_y = height * ratio
        direct = {
            track_id
            for track_id, (bbox, _score) in rois.items()
            if bbox[3] >= floor_y
        }
        selected = set(direct)

        # A rear person can be partly hidden by a front person whose box reaches
        # the bottom edge. Include only that *direct* rear neighbor when its box
        # intersects the front person's top 25%; never expand transitively.
        for track_id, (bbox, _score) in rois.items():
            if track_id in selected:
                continue
            x1, y1, x2, y2 = bbox
            candidate_width = max(1.0, x2 - x1)
            for direct_id in direct:
                sx1, sy1, sx2, sy2 = rois[direct_id][0]
                direct_width = max(1.0, sx2 - sx1)
                neighbor_margin = POSE_GATE_NEIGHBOR_MARGIN_RATIO * min(
                    candidate_width, direct_width
                )
                top_band_bottom = sy1 + (sy2 - sy1) * POSE_GATE_FRONT_TOP_BAND_RATIO
                horizontal_contact = (
                    min(x2 + neighbor_margin, sx2 + neighbor_margin)
                    > max(x1 - neighbor_margin, sx1 - neighbor_margin)
                )
                top_band_contact = min(y2, top_band_bottom) > max(y1, sy1)
                if horizontal_contact and top_band_contact:
                    selected.add(track_id)
                    break
        return selected

    @staticmethod
    def _remap_keypoints(
        keypoints: PoseKeypoints,
        old_bbox: tuple[float, float, float, float],
        new_bbox: tuple[float, float, float, float],
    ) -> PoseKeypoints:
        old_width = max(1e-6, old_bbox[2] - old_bbox[0])
        old_height = max(1e-6, old_bbox[3] - old_bbox[1])
        new_width = max(1e-6, new_bbox[2] - new_bbox[0])
        new_height = max(1e-6, new_bbox[3] - new_bbox[1])
        return tuple(
            (
                new_bbox[0] + ((point[0] - old_bbox[0]) / old_width) * new_width,
                new_bbox[1] + ((point[1] - old_bbox[1]) / old_height) * new_height,
                point[2],
            )
            for point in keypoints
        )

    def _cached_pose(
        self,
        stream_index: int,
        track_id: int,
        bbox: tuple[float, float, float, float],
    ) -> PoseKeypoints | None:
        entry = self._pose_cache.get((stream_index, track_id))
        if entry is None:
            return None
        age = self._pair_index - entry.pair_index
        if age < 0 or age > self.pose_cache_frames:
            return None
        return self._remap_keypoints(entry.keypoints, entry.bbox, bbox)

    @staticmethod
    def _with_pose(
        base_track: PersonTrack | None,
        *,
        track_id: int,
        bbox: tuple[int, int, int, int],
        confidence: float,
        keypoints: PoseKeypoints | None,
    ) -> PersonTrack:
        direction = None if keypoints is None else estimate_pose_direction(keypoints, bbox)
        if base_track is not None:
            return replace(
                base_track,
                bbox=bbox,
                confidence=confidence,
                pose_keypoints=keypoints,
                pose_direction=direction,
            )
        return PersonTrack(
            track_id=track_id,
            bbox=bbox,
            confidence=confidence,
            class_id=0,
            class_name="person",
            pose_keypoints=keypoints,
            pose_direction=direction,
        )

    def _sync_metrics(self) -> None:
        self.last_predict_ms = float(getattr(self.base, "last_predict_ms", 0.0))
        self.last_predict_breakdown_ms = dict(
            getattr(self.base, "last_predict_breakdown_ms", {})
        )
        self.last_predict_timeline = getattr(self.base, "last_predict_timeline", None)
        self.last_tracking_ms = float(getattr(self.base, "last_tracking_ms", 0.0))
        self.last_tracking_ms_by_stream = tuple(
            getattr(self.base, "last_tracking_ms_by_stream", ())
        )
        self.last_detection_counts = tuple(getattr(self.base, "last_detection_counts", ()))
        self.last_detection_records = tuple(getattr(self.base, "last_detection_records", ()))
        self.last_tracker_state_counts = tuple(
            getattr(self.base, "last_tracker_state_counts", ())
        )
        self.last_pose_decode_ms = float(getattr(self.base, "last_pose_decode_ms", 0.0))
        self.last_pose_timeline = getattr(self.pose, "last_timeline", None)
        self.last_pose_preprocess_worker_timelines = list(
            getattr(self.pose, "last_preprocess_worker_timelines", ())
        )

    def track_frames(
        self,
        frames: list[np.ndarray],
        stream_indices: list[int] | None = None,
        *,
        detector_frames: list[np.ndarray] | None = None,
        suppress_detections: bool = False,
        saved_detections: list[list[list[float]]] | None = None,
    ) -> list[BatchedTrackResult]:
        if suppress_detections or saved_detections is not None:
            raise ValueError("benchmark detection overrides are unsupported by TopDownPoseTracker")
        if not frames:
            return []
        if stream_indices is None:
            stream_indices = list(range(len(frames)))
        pair_index = self._pair_index
        scheduled_detect = (
            self._last_detect_pair is None
            or pair_index - self._last_detect_pair >= self.detect_every
        )
        detect_now = scheduled_detect or (self.adaptive_confirm and self._force_detect)
        if detect_now:
            base_results = self.base.track_frames(
                frames,
                stream_indices=stream_indices,
                detector_frames=detector_frames,
            )
            self._last_detect_pair = pair_index
            self._force_detect = bool(
                self.adaptive_confirm
                and any(
                    not bool(getattr(track, "is_activated", True))
                    for tracker in self.base.trackers
                    for track in getattr(tracker, "tracked_stracks", ())
                )
            )
        else:
            base_results = self.base.track_frames(
                frames,
                stream_indices=stream_indices,
                saved_detections=[[] for _ in frames],
            )
            self._force_detect = False
        self._sync_metrics()

        rois_by_output: list[dict[int, tuple[tuple[float, float, float, float], float]]] = []
        for output_index, stream_index in enumerate(stream_indices):
            tracker = self.base.trackers[min(int(stream_index), len(self.base.trackers) - 1)]
            detector_shape = (
                tuple(int(value) for value in detector_frames[output_index].shape[:2])
                if detector_frames is not None
                else None
            )
            original_shape = (
                tuple(int(value) for value in frames[output_index].shape[:2])
                if detector_shape is not None
                else None
            )
            rois_by_output.append(
                self._tracker_rois(
                    tracker,
                    include_recent_lost=not detect_now,
                    detector_shape=detector_shape,
                    original_shape=original_shape,
                )
            )

        fresh_poses: dict[tuple[int, int], PoseKeypoints] = {}
        self.pose.last_timeline = None
        pre_ms = infer_ms = post_ms = 0.0
        run_pose = self.pose_schedule == "all" or not detect_now
        frame_pose = callable(getattr(self.pose, "infer_frames", None))
        pose_work: list[
            tuple[int, int, tuple[float, float, float, float], np.ndarray]
        ] = []
        eligible_by_output: list[set[int]] = []
        for output_index, (stream_index, frame) in enumerate(
            zip(stream_indices, frames, strict=True)
        ):
            stream_rois = rois_by_output[output_index]
            eligible = self._pose_eligible_track_ids(int(stream_index), frame, stream_rois)
            eligible_by_output.append(eligible)
            if run_pose and not frame_pose:
                pose_work.extend(
                    (int(stream_index), int(track_id), bbox, frame)
                    for track_id, (bbox, _score) in stream_rois.items()
                    if track_id in eligible
                )

        if run_pose and frame_pose:
            pose_output_indices = [
                output_index
                for output_index, eligible in enumerate(eligible_by_output)
                if eligible
            ]
            if pose_output_indices:
                from .ultralytics_tracker import prepare_detector_frame
                from .yolo_pose_frame import match_pose_to_tracks

                pose_frames = [
                    (
                        detector_frames[output_index]
                        if detector_frames is not None
                        else prepare_detector_frame(
                            frames[output_index],
                            getattr(self.base, "detector_max_side", None),
                        )
                    )
                    for output_index in pose_output_indices
                ]
                shared_input = getattr(self.base, "last_prepared_model_input", None)
                pose_input = None
                if shared_input is not None:
                    if pose_output_indices == list(range(len(frames))):
                        pose_input = shared_input
                    elif len(pose_output_indices) == 1:
                        output_index = pose_output_indices[0]
                        pose_input = shared_input[output_index : output_index + 1]

                pose_detections, pre_ms, infer_ms, post_ms = self.pose.infer_frames(
                    pose_frames,
                    model_input=pose_input,
                )
                for local_index, output_index in enumerate(pose_output_indices):
                    stream_index = int(stream_indices[output_index])
                    eligible = eligible_by_output[output_index]
                    stream_rois = rois_by_output[output_index]
                    matches = match_pose_to_tracks(
                        pose_detections[local_index],
                        {
                            int(track_id): bbox
                            for track_id, (bbox, _score) in stream_rois.items()
                            if track_id in eligible
                        },
                        detector_shape=tuple(int(value) for value in pose_frames[local_index].shape[:2]),
                        original_shape=tuple(int(value) for value in frames[output_index].shape[:2]),
                    )
                    for track_id, keypoints in matches.items():
                        key = (stream_index, int(track_id))
                        bbox = stream_rois[int(track_id)][0]
                        fresh_poses[key] = keypoints
                        self._pose_cache[key] = _PoseCacheEntry(
                            pair_index=pair_index,
                            bbox=bbox,
                            keypoints=keypoints,
                        )
        elif pose_work:
            fresh_keypoints, pre_ms, infer_ms, post_ms = self.pose.infer_many(
                [(frame, bbox) for _stream, _track, bbox, frame in pose_work]
            )
            for (stream_index, track_id, bbox, _frame), keypoints in zip(
                pose_work,
                fresh_keypoints,
                strict=True,
            ):
                if keypoints is None:
                    continue
                key = (stream_index, track_id)
                fresh_poses[key] = keypoints
                self._pose_cache[key] = _PoseCacheEntry(
                    pair_index=pair_index,
                    bbox=bbox,
                    keypoints=keypoints,
                )

        outputs: list[BatchedTrackResult] = []
        fresh_count = cached_count = 0
        for output_index, (stream_index, base_result) in enumerate(
            zip(stream_indices, base_results, strict=True)
        ):
            person_tracks: list[PersonTrack] = []
            eligible = eligible_by_output[output_index]
            base_tracks_by_id = {
                int(track.track_id): track for track in base_result.person_tracks
            }
            for track_id, (bbox_float, score) in rois_by_output[output_index].items():
                key = (int(stream_index), int(track_id))
                keypoints = fresh_poses.get(key) if track_id in eligible else None
                if keypoints is not None:
                    fresh_count += 1
                elif track_id in eligible:
                    keypoints = self._cached_pose(int(stream_index), int(track_id), bbox_float)
                    cached_count += int(keypoints is not None)
                bbox = tuple(int(round(value)) for value in bbox_float)
                person_tracks.append(
                    self._with_pose(
                        base_tracks_by_id.get(int(track_id)),
                        track_id=int(track_id),
                        bbox=bbox,
                        confidence=float(score),
                        keypoints=keypoints,
                    )
                )
            outputs.append(
                BatchedTrackResult(
                    person_tracks=person_tracks,
                    detector_imgsz=base_result.detector_imgsz,
                    auxiliary_detections=base_result.auxiliary_detections,
                )
            )

        self.last_topdown_pose_preprocess_ms = pre_ms
        self.last_topdown_pose_inference_ms = infer_ms
        self.last_topdown_pose_postprocess_ms = post_ms
        self.last_pose_timeline = self.pose.last_timeline
        self.last_pose_preprocess_worker_timelines = list(
            self.pose.last_preprocess_worker_timelines
        )
        self.last_topdown_pose_fresh_instances = fresh_count
        self.last_topdown_pose_cached_instances = cached_count
        self.last_topdown_pose_instances = fresh_count + cached_count
        self.last_pose_decode_ms = (
            float(getattr(self.base, "last_pose_decode_ms", 0.0))
            + pre_ms
            + infer_ms
            + post_ms
        )
        self._pair_index += 1
        stale_before = self._pair_index - max(2, self.pose_cache_frames + 2)
        self._pose_cache = {
            key: entry
            for key, entry in self._pose_cache.items()
            if entry.pair_index >= stale_before
        }
        return outputs

    def reset(self) -> None:
        self.base.reset()
        self._pair_index = 0
        self._last_detect_pair = None
        self._force_detect = False
        self._pose_cache.clear()
        self.last_topdown_pose_preprocess_ms = 0.0
        self.last_topdown_pose_inference_ms = 0.0
        self.last_topdown_pose_postprocess_ms = 0.0
        self.last_topdown_pose_instances = 0
        self.last_topdown_pose_fresh_instances = 0
        self.last_topdown_pose_cached_instances = 0
        self._sync_metrics()
