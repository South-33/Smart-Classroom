from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pipeline.production.tracking.tracker import BatchedTrackResult, BatchedPersonTracker
from pipeline.production.pose.body_pose import PoseKeypoints, estimate_pose_direction
from pipeline.production.types import PersonTrack
from pipeline.production.config import DEFAULT_TOPDOWN_POSE_ENGINE_BATCH


@dataclass(slots=True)
class _PoseCacheEntry:
    pair_index: int
    bbox: tuple[float, float, float, float]
    keypoints: PoseKeypoints



class PoseEnricher:
    """Detector/tracker adapter plus the shared full-frame pose runner.

    Pose runs on camera images with person detections and ready enrollment images. The
    pose network sees the whole frame; tracker boxes only associate returned
    poses back to existing tracks. Fresh poses are cached briefly for flicker.
    """

    def __init__(
        self,
        base_tracker: BatchedPersonTracker,
        *,
        pose_runner: Any,
        pose_cache_frames: int = 2,
    ) -> None:
        if getattr(base_tracker, "task", None) != "detect":
            raise ValueError("PoseEnricher requires a detect-task base tracker")
        if pose_cache_frames < 0:
            raise ValueError("pose_cache_frames must be non-negative")
        self.base = base_tracker
        self.pose = pose_runner
        self.enrollment_gpu_queue = None
        self.enrollment_pose_capacity = None
        self.pose_backend = str(getattr(self.pose, "backend_name", "yolo_pose_frame"))
        self.pose_cache_frames = int(pose_cache_frames)
        self._pair_index = 0
        self._pose_cache: dict[tuple[int, int], _PoseCacheEntry] = {}
        self.last_topdown_pose_preprocess_ms = 0.0
        self.last_topdown_pose_inference_ms = 0.0
        self.last_topdown_pose_postprocess_ms = 0.0
        self.last_topdown_pose_batch_size = 0
        self.last_topdown_pose_instances = 0
        self.last_topdown_pose_fresh_instances = 0
        self.last_topdown_pose_cached_instances = 0
        self.last_pose_timeline: dict[str, dict[str, object]] | None = None
        self.last_pose_preprocess_worker_timelines: list[
            dict[str, dict[str, object]]
        ] = []
        # Detector GPU work completes before this worker starts. Pose then owns
        # the GPU while TrackTrack performs CPU association on the same-frame
        # detector rows, so neither model nor identity state becomes pipelined
        # across camera frames.
        self._pose_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="PoseCuda",
        )
        self._sync_metrics()

    def set_forensic_trace(self, enabled: bool) -> None:
        value = bool(enabled)
        self.base.forensic_trace_enabled = value
        self.pose.forensic_trace_enabled = value

    def close(self) -> None:
        self._pose_executor.shutdown(wait=True, cancel_futures=True)
        self.pose.close()
        base_close = getattr(self.base, "close", None)
        if callable(base_close):
            base_close()

    @property
    def trackers(self):
        return self.base.trackers

    @property
    def tracker_type(self) -> str:
        return self.base.tracker_type

    @property
    def tracker_backend(self) -> str:
        return str(getattr(self.base, "tracker_backend", "python"))

    @property
    def tracker_runtime_artifact(self) -> str | None:
        trackers = tuple(getattr(self.base, "trackers", ()) or ())
        if not trackers:
            return None
        path = getattr(trackers[0], "library_path", None)
        return None if path is None else str(path)

    @property
    def frame_rates(self):
        return self.base.frame_rates

    @property
    def detector_runtime(self) -> str:
        return self.base.detector_runtime

    @property
    def detector_runtime_artifact(self) -> str:
        return self.base.detector_runtime_artifact

    def set_frame_rates(self, frame_rates) -> None:
        self.base.set_frame_rates(frame_rates)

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
        base_track: PersonTrack,
        *,
        keypoints: PoseKeypoints | None,
    ) -> PersonTrack:
        base_track.pose_keypoints = keypoints
        base_track.pose_direction = (
            None if keypoints is None else estimate_pose_direction(keypoints, base_track.bbox)
        )
        return base_track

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

    def prelaunch_prepared_frames(self, model_frames: list[np.ndarray]):
        prelaunch = getattr(self.base, "prelaunch_prepared_frames", None)
        return None if not callable(prelaunch) else prelaunch(model_frames)

    def finish_prelaunched_frames(self, prefetch):
        finish = getattr(self.base, "finish_prelaunched_frames", None)
        if not callable(finish):
            raise RuntimeError("base tracker cannot finish prepared detector prefetch")
        return finish(prefetch)

    def track_frames(
        self,
        frames: list[np.ndarray],
        stream_indices: list[int] | None = None,
        *,
        detector_frames: list[np.ndarray] | None = None,
        detector_results: list[Any] | None = None,
    ) -> list[BatchedTrackResult]:
        if not frames:
            return []
        if stream_indices is None:
            stream_indices = list(range(len(frames)))
        pair_index = self._pair_index
        self.pose.last_timeline = None
        pose_future: Future | None = None
        pose_output_indices: list[int] = []
        pose_claim = None
        enrollment_frames: list[np.ndarray] = []

        def start_pose(results: list[Any] | None = None) -> None:
            nonlocal pose_future, pose_output_indices, pose_claim, enrollment_frames
            if pose_future is not None:
                return
            if results is not None:
                pose_output_indices = [
                    output_index
                    for output_index, result in enumerate(results)
                    if len(getattr(result, "boxes", ()))
                ]
            claim = (
                self.enrollment_gpu_queue.claim_batch(
                    "pose",
                    self.enrollment_pose_capacity(len(pose_output_indices))
                    if self.enrollment_pose_capacity is not None
                    else DEFAULT_TOPDOWN_POSE_ENGINE_BATCH - len(pose_output_indices)
                )
                if self.enrollment_gpu_queue is not None
                else None
            )
            pose_claim = claim
            enrollment_frames = [] if claim is None else claim[1]
            if not pose_output_indices and not enrollment_frames:
                return
            shared_input = getattr(self.base, "last_prepared_model_input", None)

            # Camera-only pose can queue on the GPU as soon as detector rows
            # are available. The worker still owns completion and decoding, so
            # same-frame TrackTrack CPU work overlaps the pose graph exactly as
            # before. Enrollment keeps its worker-side preparation because that
            # CPU upload work is useful overlap rather than launch delay.
            if not enrollment_frames and shared_input is not None:
                pose_input = None
                if pose_output_indices == list(range(len(frames))):
                    pose_input = shared_input
                elif len(pose_output_indices) == 1:
                    output_index = pose_output_indices[0]
                    pose_input = shared_input[output_index : output_index + 1]
                prelaunch = getattr(self.pose, "prelaunch_shared_tensor", None)
                if pose_input is not None and callable(prelaunch):
                    prelaunch(pose_input)

            def run_pose():
                from pipeline.production.detection.prepare import prepare_detector_frame

                pose_input = None
                if enrollment_frames:
                    pose_input = self.pose.prepare_mixed_input(
                        shared_input,
                        pose_output_indices,
                        enrollment_frames,
                    )
                elif shared_input is not None:
                    if pose_output_indices == list(range(len(frames))):
                        pose_input = shared_input
                    elif len(pose_output_indices) == 1:
                        output_index = pose_output_indices[0]
                        pose_input = shared_input[output_index : output_index + 1]

                # The detector and pose TensorRT engines share the exact same
                # normalized camera tensor. When that tensor is accepted,
                # building 384x640 CPU letterboxes solely so infer_frames can
                # read their shapes is redundant. Enrollment images remain
                # uploaded by prepare_mixed_input above.
                def canonical_pose_frames():
                    prepared = [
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
                    prepared.extend(enrollment_frames)
                    return prepared

                pose_frames = None
                if pose_input is None:
                    pose_frames = canonical_pose_frames()
                try:
                    detections, pre_ms, infer_ms, post_ms = self.pose.infer_frames(
                        pose_frames,
                        model_input=pose_input,
                    )
                except RuntimeError as exc:
                    if pose_frames is not None or "shared pose model input" not in str(exc):
                        raise
                    # Preserve the qualified generic path if the shared tensor
                    # seam is unexpectedly unavailable for this backend.
                    pose_frames = canonical_pose_frames()
                    detections, pre_ms, infer_ms, post_ms = self.pose.infer_frames(
                        pose_frames,
                        model_input=None,
                    )
                detector_shape = (
                    tuple(int(value) for value in pose_frames[0].shape[:2])
                    if pose_frames
                    else (int(self.pose.input_size[1]), int(self.pose.input_size[0]))
                )
                return detector_shape, detections, pre_ms, infer_ms, post_ms

            pose_future = self._pose_executor.submit(run_pose)

        base_kwargs = {} if detector_results is None else {"detector_results": detector_results}
        try:
            base_results = self.base.track_frames(
                frames,
                stream_indices=stream_indices,
                detector_frames=detector_frames,
                detections_ready_callback=start_pose,
                **base_kwargs,
            )
        except BaseException as exc:
            if pose_future is not None:
                try:
                    pose_future.result()
                except BaseException:
                    pass
            if pose_claim is not None:
                self.enrollment_gpu_queue.finish_batch(pose_claim[0], [], exc)
            raise
        self._sync_metrics()

        rois_by_output = [
            {track.track_id: (track.bbox, track.confidence) for track in result.person_tracks}
            for result in base_results
        ]

        fresh_poses: dict[tuple[int, int], PoseKeypoints] = {}
        pre_ms = infer_ms = post_ms = 0.0
        pose_batch_size = 0
        tracked_ids_by_output = [set(stream_rois) for stream_rois in rois_by_output]

        # Test doubles and portable alternate bases may not expose the
        # detections-ready callback. Preserve their old synchronous behavior.
        if pose_future is None:
            pose_output_indices = [
                output_index
                for output_index, tracked_ids in enumerate(tracked_ids_by_output)
                if tracked_ids
            ]
            start_pose()

        if pose_future is not None:
            pose_batch_size = len(pose_output_indices) + len(enrollment_frames)
            from pipeline.production.pose.yolo_pose_frame import match_pose_to_tracks

            try:
                detector_shape, pose_detections, pre_ms, infer_ms, post_ms = pose_future.result()
            except BaseException as exc:
                if pose_claim is not None:
                    self.enrollment_gpu_queue.finish_batch(pose_claim[0], [], exc)
                raise
            if pose_claim is not None:
                self.enrollment_gpu_queue.finish_batch(
                    pose_claim[0], pose_detections[len(pose_output_indices):]
                )
            for local_index, output_index in enumerate(pose_output_indices):
                stream_index = int(stream_indices[output_index])
                tracked_ids = tracked_ids_by_output[output_index]
                stream_rois = rois_by_output[output_index]
                matches = match_pose_to_tracks(
                    pose_detections[local_index],
                    {
                        int(track_id): bbox
                        for track_id, (bbox, _score) in stream_rois.items()
                        if track_id in tracked_ids
                    },
                    detector_shape=detector_shape,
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

        outputs: list[BatchedTrackResult] = []
        fresh_count = cached_count = 0
        for output_index, (stream_index, base_result) in enumerate(
            zip(stream_indices, base_results, strict=True)
        ):
            person_tracks: list[PersonTrack] = []
            tracked_ids = tracked_ids_by_output[output_index]
            for track in base_result.person_tracks:
                track_id = track.track_id
                bbox_float = track.bbox
                key = (int(stream_index), int(track_id))
                keypoints = fresh_poses.get(key) if track_id in tracked_ids else None
                if keypoints is not None:
                    fresh_count += 1
                elif track_id in tracked_ids:
                    keypoints = self._cached_pose(int(stream_index), int(track_id), bbox_float)
                    cached_count += int(keypoints is not None)
                person_tracks.append(
                    self._with_pose(
                        track,
                        keypoints=keypoints,
                    )
                )
            outputs.append(
                replace(base_result, person_tracks=person_tracks)
            )

        self.last_topdown_pose_preprocess_ms = pre_ms
        self.last_topdown_pose_inference_ms = infer_ms
        self.last_topdown_pose_postprocess_ms = post_ms
        self.last_topdown_pose_batch_size = pose_batch_size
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
        self._pose_cache.clear()
        self.last_topdown_pose_preprocess_ms = 0.0
        self.last_topdown_pose_inference_ms = 0.0
        self.last_topdown_pose_postprocess_ms = 0.0
        self.last_topdown_pose_batch_size = 0
        self.last_topdown_pose_instances = 0
        self.last_topdown_pose_fresh_instances = 0
        self.last_topdown_pose_cached_instances = 0
        self._sync_metrics()
