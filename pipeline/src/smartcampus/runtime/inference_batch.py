"""The shared production model-batch execution path.

The live engine and offline replay intentionally differ at their edges: live
capture/scheduling/publication are not present in a file replay. The shared
batch seam owns tracker + recognition preparation and snapshot resolution.
Direct face paths may still embed synchronously here for replay experiments;
production pose mode preserves a face opportunity here and lets the live engine
drain AdaFace separately so the next fresh camera pair keeps priority.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from ..timing_trace import stage_marker
from .recognition import PreparedRecognition, RecognitionPipeline, RecognitionSnapshot


PRODUCTION_BATCH_EXECUTION_CONTRACT = "tracker.observe.recognize/v2"
DEFERRED_FACE_SEARCH_BATCH_SIZE = 2
DEFERRED_RECOGNITION_BATCH_SIZE = 2
DEFERRED_ANTI_SPOOF_BATCH_SIZE = 6
MODEL_BATCH_CONTRACT_LIVE_ONLY_EDGES = (
    "camera_capture_and_latest_frame_scheduling",
    "exposure_control_and_camera_writes",
    "preview_encoding_and_ipc_publication",
    "status_and_ipc_publication",
)


def sha256_file(path: str | Path) -> str | None:
    """Return a bounded, reusable source/config digest for contract evidence."""

    candidate = Path(path)
    if not candidate.is_file():
        return None
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contract_digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_model_batch_contract(
    *,
    adapter_name: str,
    stream_order: Sequence[str],
    stream_indices: Sequence[int],
    frame_rates: Sequence[float | int | None],
    face_path_mode: str,
    config_sha256: str | None,
    adapter_source_sha256: str | None,
    shared_module_sha256: str | None,
    warmup_policy: str,
    reset_policy: str,
    synchronization_policy: str,
) -> dict[str, object]:
    """Describe the adapter conditions surrounding the shared model seam.

    This is intentionally metadata-only.  It lets live status and replay
    reports prove that they used the same stream mapping, configuration, code
    seam, and lifecycle policy without putting a diagnostic recorder in the
    hot model path.
    """

    names = [str(value) for value in stream_order]
    indices = [int(value) for value in stream_indices]
    rates = [
        None if value is None else round(float(value), 3)
        for value in frame_rates
    ]
    if not names or len(names) != len(indices) or len(names) != len(rates):
        raise ValueError("model-batch contract stream metadata must have equal lengths")
    if indices != list(range(len(names))):
        raise ValueError("model-batch contract stream indices must be contiguous")
    if len(set(names)) != len(names):
        raise ValueError("model-batch contract stream names must be unique")

    contract = {
        "contract_id": PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "adapter_name": str(adapter_name),
        "stream_order": names,
        "stream_indices": indices,
        "frame_rates": rates,
        "face_path_mode": str(face_path_mode),
        "config_sha256": config_sha256,
        "adapter_source_sha256": adapter_source_sha256,
        "shared_module_sha256": shared_module_sha256,
        "lifecycle": {
            "warmup_policy": str(warmup_policy),
            "reset_policy": str(reset_policy),
            "synchronization_policy": str(synchronization_policy),
        },
        "live_only_edges": list(MODEL_BATCH_CONTRACT_LIVE_ONLY_EDGES),
    }
    contract["contract_digest"] = _contract_digest(contract)
    contract["contract_ok"] = bool(
        contract["contract_id"] == PRODUCTION_BATCH_EXECUTION_CONTRACT
        and contract["config_sha256"]
        and contract["adapter_source_sha256"]
        and contract["shared_module_sha256"]
    )
    return contract


def validate_model_batch_contract(
    contract: dict[str, object],
    *,
    expected_adapter: str,
    expected_stream_order: Sequence[str],
) -> None:
    """Fail a replay before inference when its surrounding contract is unsafe."""

    if contract.get("contract_id") != PRODUCTION_BATCH_EXECUTION_CONTRACT:
        raise RuntimeError("unsupported production model-batch execution contract")
    if contract.get("adapter_name") != expected_adapter:
        raise RuntimeError("unexpected model-batch adapter name")
    if list(contract.get("stream_order") or []) != list(expected_stream_order):
        raise RuntimeError("model-batch stream order does not match production")
    if contract.get("contract_ok") is not True:
        raise RuntimeError("model-batch contract is missing a required code/config digest")


def capture_model_batch_input_metadata(
    *,
    frames: Sequence[np.ndarray],
    stream_indices: Sequence[int],
    stream_order: Sequence[str],
    frame_indices: Sequence[int],
    timestamps_ms: Sequence[float],
    frame_rates: Sequence[float | int | None],
) -> dict[str, object]:
    """Capture bounded input metadata without serializing or hashing it.

    This function runs in the live inference loop. It retains no frame arrays
    or pixels, so the status publisher can safely finalize the diagnostic
    manifest later without extending a camera-ring lease.
    """

    count = len(frames)
    if not (
        len(stream_indices)
        == len(stream_order)
        == len(frame_indices)
        == len(timestamps_ms)
        == len(frame_rates)
        == count
    ):
        raise ValueError("model-batch input metadata must have equal lengths")
    frame_specs: list[dict[str, object]] = []
    for frame in frames:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("model-batch frames must be HWC three-channel arrays")
        if frame.dtype != np.uint8:
            raise ValueError("model-batch frames must use uint8 camera pixels")
        frame_specs.append(
            {
                "shape": [int(value) for value in frame.shape],
                "dtype": str(frame.dtype),
                "contiguous": bool(frame.flags.c_contiguous),
            }
        )
    normalized = {
        "stream_indices": [int(value) for value in stream_indices],
        "stream_order": [str(value) for value in stream_order],
        "frame_indices": [int(value) for value in frame_indices],
        "timestamps_ms": [round(float(value), 3) for value in timestamps_ms],
        "frame_rates": [
            None if value is None else round(float(value), 3)
            for value in frame_rates
        ],
        "frame_specs": frame_specs,
        "pixel_format": "BGR/uint8/HWC",
    }
    if any(not math.isfinite(value) for value in normalized["timestamps_ms"]):
        raise ValueError("model-batch timestamps must be finite")
    return normalized


def finalize_model_batch_input_manifest(
    metadata: Mapping[str, object],
) -> dict[str, object]:
    """Add the deterministic digest in the off-thread status path."""

    normalized = dict(metadata)
    return {**normalized, "input_digest": _contract_digest(normalized)}


def build_model_batch_input_manifest(
    *,
    frames: Sequence[np.ndarray],
    stream_indices: Sequence[int],
    stream_order: Sequence[str],
    frame_indices: Sequence[int],
    timestamps_ms: Sequence[float],
    frame_rates: Sequence[float | int | None],
) -> dict[str, object]:
    """Build the complete input manifest for offline replay evidence."""

    metadata = capture_model_batch_input_metadata(
        frames=frames,
        stream_indices=stream_indices,
        stream_order=stream_order,
        frame_indices=frame_indices,
        timestamps_ms=timestamps_ms,
        frame_rates=frame_rates,
    )
    return finalize_model_batch_input_manifest(metadata)


@dataclass(slots=True)
class ProcessedModelBatch:
    """Outputs and wall timings for one production-order model batch."""

    tracked: list[Any]
    prepared: list[PreparedRecognition]
    snapshots: list[list[RecognitionSnapshot]]
    tracker_ms: float
    prepare_ms: float
    adaface_ms: float
    matching_ms: float
    timeline: dict[str, dict[str, object]] | None = None


@dataclass(slots=True)
class RecognitionWorkScheduler:
    """Bound and fairly rotate synchronous face work across camera streams."""

    max_face_attempts_per_batch: int
    next_pipeline_index: int = 0

    def __post_init__(self) -> None:
        if self.max_face_attempts_per_batch < 1:
            raise ValueError("max_face_attempts_per_batch must be positive")

    def order(self, pipeline_count: int) -> list[int]:
        if pipeline_count <= 0:
            return []
        start = self.next_pipeline_index % pipeline_count
        self.next_pipeline_index = (start + 1) % pipeline_count
        return [(start + offset) % pipeline_count for offset in range(pipeline_count)]

    def reset(self) -> None:
        self.next_pipeline_index = 0


def pop_pending_recognition_batch(
    recognition_pipelines: Sequence[RecognitionPipeline],
    *,
    batch_size: int = DEFERRED_RECOGNITION_BATCH_SIZE,
    start_index: int = 0,
) -> tuple[list[tuple[int, Any]], int]:
    """Pop one fair deferred-recognition batch in production order.

    The live engine and replay profiler share this helper so both use the same
    round-robin stream priority and batch-fill semantics.
    """

    if batch_size < 1:
        raise ValueError("deferred recognition batch_size must be positive")
    count = len(recognition_pipelines)
    if count == 0:
        return [], 0
    start = int(start_index) % count
    ordered = [(start + offset) % count for offset in range(count)]
    next_start = (start + 1) % count
    work: list[tuple[int, Any]] = []
    for _round in range(batch_size):
        added = False
        for index in ordered:
            candidate = recognition_pipelines[index].pop_pending_candidate()
            if candidate is None:
                continue
            work.append((index, candidate))
            added = True
            if len(work) >= batch_size:
                break
        if len(work) >= batch_size or not added:
            break
    return work, next_start


def pop_pending_face_search_batch(
    recognition_pipelines: Sequence[RecognitionPipeline],
    *,
    batch_size: int = DEFERRED_FACE_SEARCH_BATCH_SIZE,
    start_index: int = 0,
) -> tuple[list[tuple[int, Any]], int]:
    """Pop one fair no-wait batch of deferred SCRFD search requests."""
    if batch_size < 1:
        raise ValueError("deferred face-search batch_size must be positive")
    count = len(recognition_pipelines)
    if count == 0:
        return [], 0
    start = int(start_index) % count
    ordered = [(start + offset) % count for offset in range(count)]
    next_start = (start + 1) % count
    work: list[tuple[int, Any]] = []
    for _round in range(batch_size):
        added = False
        for index in ordered:
            request = recognition_pipelines[index].pop_pending_face_search_request()
            if request is None:
                continue
            work.append((index, request))
            added = True
            if len(work) >= batch_size:
                break
        if len(work) >= batch_size or not added:
            break
    return work, next_start


def pop_pending_anti_spoof_batch(
    recognition_pipelines: Sequence[RecognitionPipeline],
    *,
    batch_size: int = DEFERRED_ANTI_SPOOF_BATCH_SIZE,
    start_index: int = 0,
) -> tuple[list[tuple[int, Any]], int]:
    """Pop one fair PAD batch without waiting for work to accumulate.

    This mirrors deferred AdaFace ordering but consumes the earlier PAD queue.
    The engine invokes it only after checking that no fresh camera batch is
    ready, and returns to the scheduler after this single bounded unit of work.
    """

    if batch_size < 1:
        raise ValueError("deferred anti-spoof batch_size must be positive")
    count = len(recognition_pipelines)
    if count == 0:
        return [], 0
    start = int(start_index) % count
    ordered = [(start + offset) % count for offset in range(count)]
    next_start = (start + 1) % count
    work: list[tuple[int, Any]] = []
    for _round in range(batch_size):
        added = False
        for index in ordered:
            candidate = recognition_pipelines[index].pop_pending_anti_spoof_candidate()
            if candidate is None:
                continue
            work.append((index, candidate))
            added = True
            if len(work) >= batch_size:
                break
        if len(work) >= batch_size or not added:
            break
    return work, next_start


def process_model_batch(
    tracker: Any,
    frames: Sequence[np.ndarray],
    stream_indices: Sequence[int],
    recognition_pipelines: Sequence[RecognitionPipeline],
    face_embedder: Any,
    frame_indices: Sequence[int],
    timestamps_ms: Sequence[float],
    detector_frames: Sequence[np.ndarray] | None = None,
    recognition_scheduler: RecognitionWorkScheduler | None = None,
    trace_timeline: bool = False,
    inference_enabled: Sequence[bool] | None = None,
) -> ProcessedModelBatch:
    """Run one shared observation/model batch.

    ``frames``, ``stream_indices``, ``recognition_pipelines``,
    ``frame_indices``, and ``timestamps_ms`` are parallel sequences in batch
    order. Direct candidate paths are embedded once across streams. Production
    pose mode instead queues cheap face opportunities, so this function sees an
    empty candidate batch and AdaFace is drained later by the live engine.
    """

    count = len(frames)
    if not (
        len(stream_indices)
        == len(recognition_pipelines)
        == len(frame_indices)
        == len(timestamps_ms)
        == count
    ):
        raise ValueError("model batch inputs must have equal lengths")
    if detector_frames is not None and len(detector_frames) != count:
        raise ValueError("detector_frames must match model batch length")
    if inference_enabled is not None and len(inference_enabled) != count:
        raise ValueError("inference_enabled must match model batch length")
    if count == 0:
        return ProcessedModelBatch([], [], [], 0.0, 0.0, 0.0, 0.0)

    enabled = (
        [True] * count
        if inference_enabled is None
        else [bool(value) for value in inference_enabled]
    )
    if not all(enabled):
        active = [index for index, value in enumerate(enabled) if value]
        if not active:
            tracker.last_predict_ms = 0.0
            tracker.last_predict_breakdown_ms = {}
            tracker.last_predict_timeline = None
            tracker.last_pose_decode_ms = 0.0
            tracker.last_tracking_ms = 0.0
        active_result = process_model_batch(
            tracker,
            [frames[index] for index in active],
            [stream_indices[index] for index in active],
            [recognition_pipelines[index] for index in active],
            face_embedder,
            [frame_indices[index] for index in active],
            [timestamps_ms[index] for index in active],
            detector_frames=(
                None
                if detector_frames is None
                else [detector_frames[index] for index in active]
            ),
            recognition_scheduler=recognition_scheduler,
            trace_timeline=trace_timeline,
        )
        active_by_index = {source: output for output, source in enumerate(active)}
        tracked: list[Any] = []
        prepared: list[PreparedRecognition] = []
        snapshots: list[list[RecognitionSnapshot]] = []
        for index in range(count):
            output = active_by_index.get(index)
            if output is not None:
                tracked.append(active_result.tracked[output])
                prepared.append(active_result.prepared[output])
                snapshots.append(active_result.snapshots[output])
                continue
            tracked.append(SimpleNamespace(person_tracks=[], auxiliary_detections=()))
            prepared.append(
                PreparedRecognition(
                    frame_index=int(frame_indices[index]),
                    timestamp_ms=float(timestamps_ms[index]),
                    tracks=[],
                    labels={},
                    candidates=[],
                    started_at=time.perf_counter(),
                    scrfd_ms=0.0,
                    quality_ms=0.0,
                )
            )
            snapshots.append([])

        for name in (
            "last_tracking_ms_by_stream",
            "last_detection_counts",
            "last_detection_records",
            "last_tracker_state_counts",
        ):
            values = list(getattr(tracker, name, ()))
            empty: Any = (
                []
                if name == "last_detection_records"
                else (0, 0)
                if name == "last_tracker_state_counts"
                else 0
            )
            expanded = [empty for _ in range(count)]
            for output, source in enumerate(active):
                if output < len(values):
                    expanded[source] = values[output]
            setattr(tracker, name, tuple(expanded))
        return ProcessedModelBatch(
            tracked=tracked,
            prepared=prepared,
            snapshots=snapshots,
            tracker_ms=active_result.tracker_ms,
            prepare_ms=active_result.prepare_ms,
            adaface_ms=active_result.adaface_ms,
            matching_ms=active_result.matching_ms,
            timeline=active_result.timeline,
        )

    timeline: dict[str, dict[str, object]] | None = {} if trace_timeline else None

    def mark(name: str) -> None:
        if timeline is None:
            return
        timeline[name] = stage_marker(scheduler_detail=True)

    mark("batch_start")
    tracker_started = time.perf_counter()
    if detector_frames is None:
        tracked = tracker.track_frames(
            list(frames),
            stream_indices=list(stream_indices),
        )
    else:
        tracked = tracker.track_frames(
            list(frames),
            stream_indices=list(stream_indices),
            detector_frames=list(detector_frames),
        )
    tracker_ms = (time.perf_counter() - tracker_started) * 1000.0
    mark("tracker_end")
    if len(tracked) != count:
        raise RuntimeError(
            f"tracker returned {len(tracked)} results for {count} input frames"
        )

    prepared: list[PreparedRecognition | None] = [None] * count
    all_candidates: list[Any] = []
    prepare_started = time.perf_counter()
    order = (
        recognition_scheduler.order(count)
        if recognition_scheduler is not None
        else list(range(count))
    )
    remaining_attempts = (
        recognition_scheduler.max_face_attempts_per_batch
        if recognition_scheduler is not None
        else None
    )
    for index in order:
        pipeline = recognition_pipelines[index]
        prepare_kwargs = {
            "frame_index": int(frame_indices[index]),
            "timestamp_ms": float(timestamps_ms[index]),
        }
        auxiliary_detections = getattr(tracked[index], "auxiliary_detections", ())
        if auxiliary_detections:
            prepare_kwargs["auxiliary_detections"] = auxiliary_detections
        if recognition_scheduler is not None:
            prepare_kwargs["face_attempt_budget"] = remaining_attempts
        item = pipeline.prepare(
            frames[index],
            tracked[index].person_tracks,
            **prepare_kwargs,
        )
        prepared[index] = item
        if remaining_attempts is not None:
            remaining_attempts -= item.face_attempts
    completed_prepared = [item for item in prepared if item is not None]
    if len(completed_prepared) != count:
        raise RuntimeError("recognition preparation did not cover every stream")
    all_candidates = [
        candidate.detection
        for item in completed_prepared
        for candidate in item.candidates
    ]
    prepare_ms = (time.perf_counter() - prepare_started) * 1000.0
    mark("recognition_prepare_end")

    embed_started = time.perf_counter()
    observations = (
        face_embedder.embed_detections_batch(all_candidates)
        if all_candidates
        else []
    )
    adaface_ms = (time.perf_counter() - embed_started) * 1000.0
    mark("adaface_end")
    if len(observations) != len(all_candidates):
        raise RuntimeError(
            f"face embedder returned {len(observations)} observations for "
            f"{len(all_candidates)} candidates"
        )

    snapshots: list[list[RecognitionSnapshot]] = []
    observation_offset = 0
    matching_started = time.perf_counter()
    for pipeline, item in zip(recognition_pipelines, completed_prepared, strict=True):
        if not getattr(item, "tracks", ()) and not item.candidates:
            snapshots.append([])
            continue
        candidate_count = len(item.candidates)
        item_snapshots = pipeline.resolve(
            item,
            observations[observation_offset : observation_offset + candidate_count],
        )
        snapshots.append(item_snapshots)
        observation_offset += candidate_count
    matching_ms = (time.perf_counter() - matching_started) * 1000.0
    mark("matching_end")

    return ProcessedModelBatch(
        tracked=tracked,
        prepared=completed_prepared,
        snapshots=snapshots,
        tracker_ms=tracker_ms,
        prepare_ms=prepare_ms,
        adaface_ms=adaface_ms,
        matching_ms=matching_ms,
        timeline=timeline,
    )
