"""The shared production model-batch execution path.

The live engine and offline replay intentionally differ at their edges: live
capture/scheduling/publication are not present in a file replay.  They must not
differ in the tracker -> recognition preparation -> shared AdaFace embedding ->
identity resolution sequence, though.  Keeping that sequence here makes the
replay a measurement of production-owned work instead of a second pipeline
implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from .recognition import PreparedRecognition, RecognitionPipeline, RecognitionSnapshot


PRODUCTION_BATCH_EXECUTION_CONTRACT = "tracker.prepare.embed.resolve/v1"
MODEL_BATCH_CONTRACT_LIVE_ONLY_EDGES = (
    "camera_capture_and_latest_frame_scheduling",
    "exposure_control_and_camera_writes",
    "preview_encoding_and_ipc_publication",
    "passage_reconciliation_and_status_publication",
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


def build_model_batch_input_manifest(
    *,
    frames: Sequence[np.ndarray],
    stream_indices: Sequence[int],
    stream_order: Sequence[str],
    frame_indices: Sequence[int],
    timestamps_ms: Sequence[float],
    frame_rates: Sequence[float | int | None],
) -> dict[str, object]:
    """Summarize the exact inputs supplied to ``process_model_batch``.

    The manifest contains shapes and timing metadata, never image pixels.  It
    is suitable for a bounded trace and makes a replay's adapter assumptions
    inspectable beside its timings.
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
    return {
        **normalized,
        "input_digest": _contract_digest(normalized),
    }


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


def process_model_batch(
    tracker: Any,
    frames: Sequence[np.ndarray],
    stream_indices: Sequence[int],
    recognition_pipelines: Sequence[RecognitionPipeline],
    face_embedder: Any,
    frame_indices: Sequence[int],
    timestamps_ms: Sequence[float],
) -> ProcessedModelBatch:
    """Run one model batch in the exact order used by the live engine.

    ``frames``, ``stream_indices``, ``recognition_pipelines``,
    ``frame_indices``, and ``timestamps_ms`` are parallel sequences in batch
    order.  The shared embedder is called once for all candidates, preserving
    the cross-camera batching behavior of production.  Empty candidate batches
    do not call the embedder at all.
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
    if count == 0:
        return ProcessedModelBatch([], [], [], 0.0, 0.0, 0.0, 0.0)

    tracker_started = time.perf_counter()
    tracked = tracker.track_frames(list(frames), stream_indices=list(stream_indices))
    tracker_ms = (time.perf_counter() - tracker_started) * 1000.0
    if len(tracked) != count:
        raise RuntimeError(
            f"tracker returned {len(tracked)} results for {count} input frames"
        )

    prepared: list[PreparedRecognition] = []
    all_candidates: list[Any] = []
    prepare_started = time.perf_counter()
    for frame, result, pipeline, frame_index, timestamp_ms in zip(
        frames,
        tracked,
        recognition_pipelines,
        frame_indices,
        timestamps_ms,
        strict=True,
    ):
        item = pipeline.prepare(
            frame,
            result.person_tracks,
            frame_index=int(frame_index),
            timestamp_ms=float(timestamp_ms),
        )
        prepared.append(item)
        all_candidates.extend(candidate.detection for candidate in item.candidates)
    prepare_ms = (time.perf_counter() - prepare_started) * 1000.0

    embed_started = time.perf_counter()
    observations = (
        face_embedder.embed_detections_batch(all_candidates)
        if all_candidates
        else []
    )
    adaface_ms = (time.perf_counter() - embed_started) * 1000.0
    if len(observations) != len(all_candidates):
        raise RuntimeError(
            f"face embedder returned {len(observations)} observations for "
            f"{len(all_candidates)} candidates"
        )

    snapshots: list[list[RecognitionSnapshot]] = []
    observation_offset = 0
    matching_started = time.perf_counter()
    for pipeline, item in zip(recognition_pipelines, prepared, strict=True):
        candidate_count = len(item.candidates)
        item_snapshots = pipeline.resolve(
            item,
            observations[observation_offset : observation_offset + candidate_count],
        )
        snapshots.append(item_snapshots)
        observation_offset += candidate_count
    matching_ms = (time.perf_counter() - matching_started) * 1000.0

    return ProcessedModelBatch(
        tracked=tracked,
        prepared=prepared,
        snapshots=snapshots,
        tracker_ms=tracker_ms,
        prepare_ms=prepare_ms,
        adaface_ms=adaface_ms,
        matching_ms=matching_ms,
    )
