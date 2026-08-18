from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .ultralytics_batched import BatchedTrackResult, UltralyticsBatchedByteTracker
from .ultralytics_tracker import detector_to_original_xyxy
from ..body_pose import PoseKeypoints, estimate_pose_direction
from ..types import PersonTrack


@dataclass(slots=True)
class _PoseCacheEntry:
    pair_index: int
    bbox: tuple[float, float, float, float]
    keypoints: PoseKeypoints


class RTMPoseCudaRunner:
    """Minimal RTMPose SimCC ONNX Runtime CUDA runner.

    The preprocessing/decoding matches the released MMPose/RTMLib 256x192
    top-down contract used by the SmartCampus research probes. Person crops are
    always generated from the original decoded camera frame.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: tuple[int, int] = (192, 256),
        padding: float = 1.25,
        simcc_split_ratio: float = 2.0,
    ) -> None:
        import onnxruntime as ort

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
        width, height = self.input_size
        self._input_ort = ort.OrtValue.ortvalue_from_shape_and_type(
            [1, 3, height, width], np.float32, "cuda", 0
        )
        self._output_orts = (
            ort.OrtValue.ortvalue_from_shape_and_type(
                [1, 17, int(width * self.simcc_split_ratio)], np.float32, "cuda", 0
            ),
            ort.OrtValue.ortvalue_from_shape_and_type(
                [1, 17, int(height * self.simcc_split_ratio)], np.float32, "cuda", 0
            ),
        )
        self._io_binding = self.session.io_binding()
        self._io_binding.bind_ortvalue_input(self.input_name, self._input_ort)
        for name, output in zip(self.output_names, self._output_orts, strict=True):
            self._io_binding.bind_ortvalue_output(name, output)
        self._warmup()

    def _warmup(self) -> None:
        width, height = self.input_size
        sample = np.zeros((1, 3, height, width), dtype=np.float32)
        self._run_inference(sample)

    def _run_inference(self, input_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._input_ort.update_inplace(input_tensor)
        self.session.run_with_iobinding(self._io_binding)
        return self._output_orts[0].numpy(), self._output_orts[1].numpy()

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

    def infer_one(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> tuple[PoseKeypoints, float, float, float]:
        started = time.perf_counter()
        input_tensor, center, scale = self._preprocess(frame, bbox)
        preprocess_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        simcc_x, simcc_y = self._run_inference(input_tensor)
        inference_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        batch, keypoint_count, _ = simcc_x.shape
        if batch != 1:
            raise RuntimeError(f"RTMPose batch-1 runner received output batch {batch}")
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
        keypoints: PoseKeypoints = tuple(
            (float(point[0]), float(point[1]), float(score))
            for point, score in zip(locations, scores, strict=True)
        )
        postprocess_ms = (time.perf_counter() - started) * 1000.0
        return keypoints, preprocess_ms, inference_ms, postprocess_ms


INSIDE_POSE_NEAR_FLOOR_RATIO = 0.76
POSE_GATE_EDGE_MARGIN_RATIO = 0.01


class RTMPoseTopDownTracker:
    """Canonical detector/tracker adapter plus staggered RTMPose-T.

    Detection runs every ``detect_every`` model batches. On the in-between
    batches FastTracker advances with an empty detection set and its predicted
    original-frame ROI is sent to RTMPose. Fresh poses are cached for at most
    ``pose_cache_frames`` and affine-remapped to the track's current bbox on
    detector frames so the existing recognition pipeline can remain unchanged.
    """

    def __init__(
        self,
        base_tracker: UltralyticsBatchedByteTracker,
        *,
        pose_model: str | Path,
        pose_input: tuple[int, int] = (192, 256),
        detect_every: int = 2,
        pose_schedule: str = "skip",
        pose_cache_frames: int = 2,
        adaptive_confirm: bool = True,
        pose_gate_floor_ratios: dict[int, float | None] | None = None,
    ) -> None:
        if getattr(base_tracker, "task", None) != "detect":
            raise ValueError("RTMPoseTopDownTracker requires a detect-task base tracker")
        if detect_every < 1:
            raise ValueError("detect_every must be positive")
        if pose_schedule not in {"all", "skip"}:
            raise ValueError("pose_schedule must be 'all' or 'skip'")
        if pose_cache_frames < 0:
            raise ValueError("pose_cache_frames must be non-negative")
        self.base = base_tracker
        self.pose = RTMPoseCudaRunner(pose_model, input_size=pose_input)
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
        self.last_topdown_detect_now = True
        self._sync_metrics()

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

    def _stream_pose_eligible(
        self,
        stream_index: int,
        frame: np.ndarray,
        rois: dict[int, tuple[tuple[float, float, float, float], float]],
    ) -> bool:
        """Gate only clearly distant inside tracks; fail open everywhere else.

        For the fixed SmartCampus camera geometry, bbox bottom is a better
        ground-plane distance cue than person width/height.  If any person in
        the stream is near, pose the whole group so a partially occluded rear
        person is not dropped just because its detector box shrank.
        """
        ratio = self.pose_gate_floor_ratios.get(int(stream_index))
        if ratio is None or not rois:
            return bool(rois)
        height, width = frame.shape[:2]
        floor_y = float(height) * ratio
        margin_x = max(1.0, float(width) * POSE_GATE_EDGE_MARGIN_RATIO)
        margin_y = max(1.0, float(height) * POSE_GATE_EDGE_MARGIN_RATIO)
        for bbox, _score in rois.values():
            x1, y1, x2, y2 = bbox
            if y2 >= floor_y:
                return True
            if (
                x1 <= margin_x
                or y1 <= margin_y
                or x2 >= float(width) - margin_x
                or y2 >= float(height) - margin_y
            ):
                return True
        return False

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

    def _sync_metrics(self) -> None:
        self.last_predict_ms = float(getattr(self.base, "last_predict_ms", 0.0))
        self.last_predict_breakdown_ms = dict(
            getattr(self.base, "last_predict_breakdown_ms", {})
        )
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
            raise ValueError("benchmark detection overrides are unsupported by RTMPoseTopDownTracker")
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
        self.last_topdown_detect_now = bool(detect_now)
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
        pre_ms = infer_ms = post_ms = 0.0
        run_pose = self.pose_schedule == "all" or not detect_now
        if run_pose:
            for output_index, (stream_index, frame) in enumerate(
                zip(stream_indices, frames, strict=True)
            ):
                stream_rois = rois_by_output[output_index]
                if not self._stream_pose_eligible(int(stream_index), frame, stream_rois):
                    continue
                for track_id, (bbox, _score) in stream_rois.items():
                    keypoints, pre, infer, post = self.pose.infer_one(frame, bbox)
                    pre_ms += pre
                    infer_ms += infer
                    post_ms += post
                    fresh_poses[(int(stream_index), int(track_id))] = keypoints
                    self._pose_cache[(int(stream_index), int(track_id))] = _PoseCacheEntry(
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
            for track_id, (bbox_float, score) in rois_by_output[output_index].items():
                key = (int(stream_index), int(track_id))
                keypoints = fresh_poses.get(key)
                if keypoints is not None:
                    fresh_count += 1
                else:
                    keypoints = self._cached_pose(int(stream_index), int(track_id), bbox_float)
                    cached_count += int(keypoints is not None)
                bbox = tuple(int(round(value)) for value in bbox_float)
                person_tracks.append(
                    PersonTrack(
                        track_id=int(track_id),
                        bbox=bbox,
                        confidence=float(score),
                        class_id=0,
                        class_name="person",
                        pose_keypoints=keypoints,
                        pose_direction=(
                            None
                            if keypoints is None
                            else estimate_pose_direction(keypoints, bbox)
                        ),
                    )
                )
            outputs.append(
                BatchedTrackResult(
                    person_tracks=person_tracks,
                    detector_imgsz=base_result.detector_imgsz,
                )
            )

        self.last_topdown_pose_preprocess_ms = pre_ms
        self.last_topdown_pose_inference_ms = infer_ms
        self.last_topdown_pose_postprocess_ms = post_ms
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
        self.last_topdown_detect_now = True
        self._sync_metrics()
