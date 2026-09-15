"""Fast passage-model replay from already-spent local tracker traces.

This is a development diagnostic, not real-world qualification.  It starts at
the production tracker boundary and deliberately reuses ``ContinuityOwner``,
``SceneFeatureStream``, and ``PassageModelRuntime`` so architecture experiments
do not require another detector/video pass.  The saved tracker rows may predate
the current tracker build; that limitation is recorded in every output receipt.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.continuity import ContinuityOwner, ContinuityStream
from smartcampus.passage.features import (
    SceneFeatureConfig,
    SceneFrame,
    SceneFeatureSample,
    SceneFeatureStream,
    scene_frame_from_continuity,
)
from smartcampus.passage.model import PassageModelRuntime, load_passage_model
from smartcampus.types import PersonTrack


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _person_track(payload: Mapping[str, Any]) -> PersonTrack:
    return PersonTrack(
        track_id=int(payload["track_id"]),
        bbox=tuple(int(round(float(value))) for value in payload["bbox"][:4]),
        confidence=float(payload.get("confidence", 1.0)),
        association_stage=payload.get("association_stage"),
        association_cost=(
            None if payload.get("association_cost") is None else float(payload["association_cost"])
        ),
        association_margin=(
            None if payload.get("association_margin") is None else float(payload["association_margin"])
        ),
        association_reciprocal=(
            None
            if payload.get("association_reciprocal") is None
            else bool(payload["association_reciprocal"])
        ),
    )


def _slot_payload(row: Mapping[str, Any], slot: str) -> Mapping[str, Any]:
    tracks = row.get("tracks")
    if isinstance(tracks, Mapping) and isinstance(tracks.get(slot), Mapping):
        return tracks[slot]
    payload = row.get(slot)
    if not isinstance(payload, Mapping):
        raise ValueError(f"tracker trace row has no {slot} payload")
    return payload


def _row_timestamp_ms(row: Mapping[str, Any], slots: Sequence[Mapping[str, Any]]) -> float:
    """Return the production passage clock for one archived tracker row.

    Live passage sampling is clocked by the freshest camera packet capture, not
    by the later recorder write time.  Older Session4 traces already carry an
    explicit relative pair timestamp, so keep that first.  Recorder monotonic
    time is only a fallback for archives that do not preserve capture clocks.
    """

    direct = row.get("timestamp_ms")
    if direct is not None:
        return float(direct)
    captured = [
        float(source["captured_at_ns"]) / 1_000_000.0
        for slot in ("A", "B")
        if isinstance((source := row.get(slot)), Mapping)
        and source.get("captured_at_ns") is not None
    ]
    if captured:
        return max(captured)
    recorded_ns = row.get("recorded_at_monotonic_ns")
    if recorded_ns is not None:
        return float(recorded_ns) / 1_000_000.0
    timestamps = [
        float(track["timestamp_ms"])
        for payload in slots
        for track in payload.get("tracks", ())
        if track.get("timestamp_ms") is not None
    ]
    if timestamps:
        return max(timestamps)
    raise ValueError("tracker trace row has no usable timestamp")


def _source_timestamp_ms(
    row: Mapping[str, Any],
    *,
    slot: str,
    payload: Mapping[str, Any],
    decision_ms: float,
) -> float:
    source = row.get(slot)
    if isinstance(source, Mapping) and source.get("captured_at_ns") is not None:
        return float(source["captured_at_ns"]) / 1_000_000.0
    direct = payload.get("timestamp_ms")
    if direct is not None:
        return float(direct)
    track_timestamps = [
        float(track["timestamp_ms"])
        for track in payload.get("tracks", ())
        if track.get("timestamp_ms") is not None
    ]
    return max(track_timestamps, default=decision_ms)


def continuity_streams_from_trace_row(
    row: Mapping[str, Any],
) -> tuple[float, tuple[ContinuityStream, ContinuityStream]]:
    """Adapt either Session4 tracker_trace or archival samples.jsonl rows."""

    payloads = [_slot_payload(row, slot) for slot in ("A", "B")]
    decision_ms = _row_timestamp_ms(row, payloads)
    streams: list[ContinuityStream] = []
    for slot, role, payload in zip(
        ("A", "B"),
        ("inside", "outside"),
        payloads,
        strict=True,
    ):
        frame_size = payload.get("frame_size") or (1920, 1080)
        track_rows = payload.get("tracks") or ()
        source_ms = _source_timestamp_ms(
            row,
            slot=slot,
            payload=payload,
            decision_ms=decision_ms,
        )
        frame_index = payload.get("frame_index")
        if frame_index is None:
            source = row.get(slot)
            if isinstance(source, Mapping):
                frame_index = source.get("frame_index")
        streams.append(
            ContinuityStream(
                slot_id=slot,
                camera_role=role,
                frame_index=0 if frame_index is None else int(frame_index),
                timestamp_ms=source_ms,
                frame_size=(int(frame_size[0]), int(frame_size[1])),
                tracks=tuple(_person_track(track) for track in track_rows),
            )
        )
    return decision_ms, (streams[0], streams[1])


def _load_jsonl(path: Path) -> Iterator[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True, slots=True)
class SpentFeatureSequence:
    features: np.ndarray
    timestamps_ms: np.ndarray
    trace_rows: int


@dataclass(frozen=True, slots=True)
class SpentFeatureSamples:
    samples: tuple[SceneFeatureSample, ...]
    trace_rows: int


@dataclass(frozen=True, slots=True)
class SpentSceneFrames:
    frames: tuple[SceneFrame, ...]
    trace_rows: int


def inspect_trace_contract(trace_path: Path) -> dict[str, Any]:
    """Describe which production feature inputs an archived trace can reproduce.

    Old recorder archives contain useful post-tracker boxes but not necessarily
    every SFSORT association field used by feature-v2.  Missing keys must not be
    silently confused with a real numeric zero when interpreting replay scores.
    """

    row_count = 0
    track_rows = 0
    track_rows_with_association_keys = 0
    track_rows_with_confidence = 0
    rows_with_explicit_pair_clock = 0
    rows_with_capture_clock = 0
    rows_with_recorder_clock = 0
    association_keys = (
        "association_stage",
        "association_cost",
        "association_margin",
        "association_reciprocal",
    )
    for row in _load_jsonl(trace_path):
        row_count += 1
        rows_with_explicit_pair_clock += int(row.get("timestamp_ms") is not None)
        rows_with_recorder_clock += int(row.get("recorded_at_monotonic_ns") is not None)
        rows_with_capture_clock += int(
            all(
                isinstance((source := row.get(slot)), Mapping)
                and source.get("captured_at_ns") is not None
                for slot in ("A", "B")
            )
        )
        for slot in ("A", "B"):
            payload = _slot_payload(row, slot)
            for track in payload.get("tracks", ()):
                if not isinstance(track, Mapping):
                    continue
                track_rows += 1
                track_rows_with_confidence += int("confidence" in track)
                track_rows_with_association_keys += int(
                    all(key in track for key in association_keys)
                )

    association_key_coverage = (
        1.0
        if track_rows == 0
        else track_rows_with_association_keys / track_rows
    )
    confidence_key_coverage = (
        1.0 if track_rows == 0 else track_rows_with_confidence / track_rows
    )
    return {
        "rows": row_count,
        "track_rows": track_rows,
        "track_rows_with_confidence": track_rows_with_confidence,
        "confidence_key_coverage": confidence_key_coverage,
        "confidence_feature_contract_complete": confidence_key_coverage == 1.0,
        "track_rows_with_association_keys": track_rows_with_association_keys,
        "association_key_coverage": association_key_coverage,
        "association_feature_contract_complete": association_key_coverage == 1.0,
        "feature_v2_tracker_contract_complete": (
            confidence_key_coverage == 1.0 and association_key_coverage == 1.0
        ),
        "rows_with_explicit_pair_clock": rows_with_explicit_pair_clock,
        "rows_with_capture_clock": rows_with_capture_clock,
        "rows_with_recorder_clock": rows_with_recorder_clock,
        "production_feature_clock_replayable": (
            row_count == 0
            or rows_with_explicit_pair_clock == row_count
            or rows_with_capture_clock == row_count
        ),
    }


def build_spent_scene_frames(
    trace_path: Path,
) -> SpentSceneFrames:
    """Rebuild shared anonymous causal scene frames from one tracker boundary."""

    continuity = ContinuityOwner(run_id=f"spent-sequence:{trace_path.stem}")
    frames: list[SceneFrame] = []
    trace_rows = 0
    timestamp_offset_ms: float | None = None
    for row in _load_jsonl(trace_path):
        decision_ms, streams = continuity_streams_from_trace_row(row)
        if timestamp_offset_ms is None:
            timestamp_offset_ms = decision_ms if decision_ms > 1_000_000.0 else 0.0
        offset = float(timestamp_offset_ms)
        relative_decision_ms = decision_ms - offset
        relative_streams = tuple(
            ContinuityStream(
                slot_id=stream.slot_id,
                camera_role=stream.camera_role,
                frame_index=stream.frame_index,
                timestamp_ms=stream.timestamp_ms - offset,
                frame_size=stream.frame_size,
                tracks=stream.tracks,
            )
            for stream in streams
        )
        update = continuity.observe(relative_streams)
        frames.append(
            scene_frame_from_continuity(update, timestamp_ms=relative_decision_ms)
        )
        trace_rows += 1
    return SpentSceneFrames(frames=tuple(frames), trace_rows=trace_rows)


def build_spent_feature_samples(
    trace_path: Path,
    *,
    sample_hz: float,
    history_ms: float,
    scene_config: SceneFeatureConfig,
) -> SpentFeatureSamples:
    """Rebuild shared causal feature samples from one saved tracker boundary."""

    built = build_spent_scene_frames(trace_path)
    feature_stream = SceneFeatureStream(
        sample_hz=sample_hz,
        history_ms=history_ms,
        config=scene_config,
    )
    samples: list[SceneFeatureSample] = []
    for frame in built.frames:
        sample = feature_stream.observe(frame)
        if sample is not None:
            samples.append(sample)
    return SpentFeatureSamples(samples=tuple(samples), trace_rows=built.trace_rows)


def build_spent_feature_sequence(
    trace_path: Path,
    *,
    sample_hz: float,
    history_ms: float,
    scene_config: SceneFeatureConfig,
) -> SpentFeatureSequence:
    """Rebuild exact feature-v2 bytes from shared tracker-boundary samples."""

    built = build_spent_feature_samples(
        trace_path,
        sample_hz=sample_hz,
        history_ms=history_ms,
        scene_config=scene_config,
    )
    return SpentFeatureSequence(
        features=np.asarray([sample.values for sample in built.samples], dtype=np.float32).reshape(
            (-1, scene_config.feature_count)
        ),
        timestamps_ms=np.asarray(
            [sample.timestamp_ms for sample in built.samples],
            dtype=np.float64,
        ),
        trace_rows=built.trace_rows,
    )


def _aware_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include timezone: {value!r}")
    return parsed


def archival_truth_for_session(
    truth: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert one exhaustive archival UTC review window to relative seconds."""

    session_id = str(manifest.get("session_id") or "")
    windows = [
        row
        for row in truth.get("windows", ())
        if isinstance(row, Mapping)
        and str(row.get("anchor_session_id") or "") == session_id
    ]
    if len(windows) != 1:
        raise ValueError(
            f"expected exactly one archival truth window for {session_id!r}, found {len(windows)}"
        )
    window = windows[0]
    if not bool(window.get("exhaustive")):
        raise ValueError("spent archival scoring requires an exhaustive reviewed window")
    started_at = _aware_datetime(str(manifest["started_at"]))
    events: list[dict[str, Any]] = []
    for crossing in window.get("crossings") or ():
        start_utc, end_utc = crossing["time_window_utc"]
        events.append(
            {
                "event_id": crossing.get("truth_id"),
                "direction": crossing["direction"],
                "start_seconds": (
                    _aware_datetime(str(start_utc)) - started_at
                ).total_seconds(),
                "end_seconds": (
                    _aware_datetime(str(end_utc)) - started_at
                ).total_seconds(),
                "review_note": crossing.get("review_note"),
            }
        )
    return {
        "events": events,
        "window_id": window.get("window_id"),
        "session_id": session_id,
        "challenge": window.get("challenge"),
        "review_note": window.get("review_note"),
        "exhaustive": True,
    }


def score_interval_events(
    actual: Sequence[Mapping[str, Any]],
    ground_truth: Mapping[str, Any],
    *,
    tolerance_ms: float = 1_500.0,
) -> dict[str, Any]:
    """Use the existing real-replay contract: direction plus labelled interval."""

    if tolerance_ms < 0.0:
        raise ValueError("interval matching tolerance must be non-negative")

    expected = list(ground_truth.get("events") or ())
    unmatched = set(range(len(actual)))
    matches: list[dict[str, Any]] = []
    misses: list[Mapping[str, Any]] = []
    for truth in expected:
        start_ms = float(truth["start_seconds"]) * 1000.0
        end_ms = float(truth["end_seconds"]) * 1000.0
        candidates = [
            index
            for index in unmatched
            if actual[index].get("direction") == truth.get("direction")
            and start_ms - tolerance_ms
            <= float(actual[index]["timestamp_ms"])
            <= end_ms + tolerance_ms
        ]
        if not candidates:
            misses.append(truth)
            continue
        midpoint = (start_ms + end_ms) * 0.5
        selected = min(
            candidates,
            key=lambda index: abs(float(actual[index]["timestamp_ms"]) - midpoint),
        )
        unmatched.remove(selected)
        matches.append({"expected": truth, "actual": actual[selected]})
    false_events = [actual[index] for index in sorted(unmatched)]
    precision = len(matches) / max(1, len(matches) + len(false_events))
    recall = len(matches) / max(1, len(expected))
    return {
        "expected_events": len(expected),
        "matched_events": len(matches),
        "missed_events": misses,
        "false_events": false_events,
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(1e-12, precision + recall),
        "matching_tolerance_ms": tolerance_ms,
        "matches": matches,
    }


def replay_spent_trace(
    *,
    trace_path: Path,
    model_path: Path,
    ground_truth: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    manifest_path: Path | None = None,
    startup_warmup_ms: float = 0.0,
) -> dict[str, Any]:
    if startup_warmup_ms < 0.0:
        raise ValueError("startup_warmup_ms must be non-negative")
    # Tiny single-step GRUs are dramatically slower when PyTorch fans each
    # 15 Hz tick across the desktop thread pool.  Production inference is also
    # single-owner, so keep this diagnostic deterministic and low-overhead.
    torch.set_num_threads(1)
    loaded = load_passage_model(model_path)
    trace_contract = inspect_trace_contract(trace_path)
    sequence = build_spent_feature_sequence(
        trace_path,
        sample_hz=loaded.config.sample_hz,
        history_ms=loaded.config.history_ms,
        scene_config=loaded.config.scene_features,
    )
    runtime = PassageModelRuntime(loaded)
    events: list[dict[str, Any]] = []
    suppressed_startup_events: list[dict[str, Any]] = []
    for timestamp_ms, values in zip(
        sequence.timestamps_ms,
        sequence.features,
        strict=True,
    ):
        sample = SceneFeatureSample(
            timestamp_ms=float(timestamp_ms),
            values=tuple(float(value) for value in values.tolist()),
        )
        event = runtime.observe(sample)
        if event is not None:
            event_row = {
                "transfer": event.transfer,
                "direction": event.direction,
                "timestamp_ms": event.timestamp_ms,
                "decision_timestamp_ms": sample.timestamp_ms,
            }
            if sample.timestamp_ms < startup_warmup_ms:
                suppressed_startup_events.append(event_row)
            else:
                events.append(event_row)

    result: dict[str, Any] = {
        "schema_version": 1,
        "mode": "spent_tracker_boundary_diagnostic",
        "trace": {
            "path": str(trace_path),
            "sha256": _sha256(trace_path),
            "rows": sequence.trace_rows,
            "feature_contract": trace_contract,
        },
        "model": {
            "path": str(model_path),
            "sha256": _sha256(model_path),
            "metadata_sha256": _sha256(Path(f"{model_path}.json")),
            "feature_count": loaded.config.feature_count,
            "grid_rows": loaded.config.scene_features.grid_rows,
            "grid_cols": loaded.config.scene_features.grid_cols,
        },
        "sampled_ticks": len(sequence.timestamps_ms),
        "startup_warmup_ms": startup_warmup_ms,
        "suppressed_startup_events": suppressed_startup_events,
        "events": events,
        "limitations": [
            "The saved local tracker rows may predate the current production tracker build.",
            "This replay begins at the tracker boundary; detector and tracker inference are not rerun.",
            *(
                [
                    "This archive does not preserve the complete SFSORT association-key contract used by feature-v2; missing association inputs replay as absent/zero and the score is not a full-fidelity feature-v2 real evaluation."
                ]
                if not trace_contract["association_feature_contract_complete"]
                else []
            ),
            "Use full production video replay and untouched candidate-blind real evidence for qualification.",
        ],
    }
    if manifest is not None:
        result["manifest"] = {
            "path": None if manifest_path is None else str(manifest_path),
            "sha256": None if manifest_path is None else _sha256(manifest_path),
            "session_id": manifest.get("session_id"),
            "started_at": manifest.get("started_at"),
        }
    if ground_truth is not None:
        score_truth = ground_truth
        if ground_truth.get("windows") is not None:
            if manifest is None:
                raise ValueError("archival window truth requires a session manifest")
            score_truth = archival_truth_for_session(ground_truth, manifest=manifest)
            result["reviewed_window"] = score_truth
        result["score"] = score_interval_events(events, score_truth)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Session manifest used to align archival UTC truth to trace-relative time.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--startup-warmup-ms",
        type=float,
        default=0.0,
        help=(
            "Development-only emission bootstrap. The model still observes all startup ticks; "
            "events decided before this relative time are reported separately instead of scored."
        ),
    )
    args = parser.parse_args()
    ground_truth = (
        None
        if args.ground_truth is None
        else json.loads(args.ground_truth.read_text(encoding="utf-8-sig"))
    )
    manifest_path = args.manifest
    if manifest_path is None:
        candidate = args.trace.with_name("manifest.json")
        if candidate.is_file():
            manifest_path = candidate
    manifest = (
        None
        if manifest_path is None
        else json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    )
    result = replay_spent_trace(
        trace_path=args.trace,
        model_path=args.model,
        ground_truth=ground_truth,
        manifest=manifest,
        manifest_path=manifest_path,
        startup_warmup_ms=args.startup_warmup_ms,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()

