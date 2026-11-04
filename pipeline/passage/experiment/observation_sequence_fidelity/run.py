"""Diagnosis-only real/synthetic Passage observation-sequence fidelity census.

Reviewed real evidence selects mechanisms to reproduce; it never selects model
weights, thresholds, decoder settings, or synthetic operating parameters. The
synthetic side uses fresh independently seeded worlds and the same RuntimeTape
boundary as production. Synthetic actor identity is scorer-only and is used
only after runtime observations exist to identify the truth actor's anonymous
camera-local track fragments for this diagnostic.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.installed_evaluation import (
    _combined_recorded_runtime_tape,
    _timing_report,
    map_reviewed_intervals_to_capture_time,
)
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world


ROOT = Path(__file__).resolve().parents[4]
P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
REAL_REPORT = ROOT / "pipeline/passage/output/tmp/p065-fixed-camera-integrity.json"
REAL_MANIFEST = ROOT / "pipeline/passage/review/labels/passage_current_real_benchmark.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/observation-sequence-fidelity-census-20261104.json"

EXPECTED_P065_SHA256 = "77dd5dfa8ae9e2f34c614df9c659668f2cfdbee78c5c360da4d03056cb67faf3"
EXPECTED_REAL_REPORT_SHA256 = "01372cc8e1dce72fa5e40ad2fbc88b42bcb8c8920b9133544a018cd51ed6a932"
EXPECTED_REAL_MANIFEST_SHA256 = "4ee86e65a5a1c698534e9778dc79cb627d8aa95e4b95bf5c90646bfca4691611"

SYNTHETIC_SEED = 2026114190
WINDOW_MS = 2_000.0
OFFSETS_MS = (-1500.0, -1000.0, -500.0, 0.0, 500.0, 1000.0, 1500.0)
NEAREST_TOLERANCE_MS = 300.0
SYNTHETIC_COUNTS = CurriculumCounts(
    ordinary=0,
    crowded=0,
    mirrored_crowded=0,
    reverse_edge_negative=0,
    slow_out_and_back=0,
    archive_failure_per_pattern=0,
    near_jamb_transfer=0,
    inside_edge_entry_transfer=0,
    multi_crossing=2,
    continuous_stream=1,
    local_multiplicity=2,
    handoff_robustness=0,
    dense_crowd=4,
    tangential_edge_transfer=1,
)


def _source_destination(direction: str) -> tuple[str, str]:
    if direction == "exit":
        return "inside", "outside"
    if direction == "entry":
        return "outside", "inside"
    raise ValueError(f"unexpected direction: {direction}")


def _event_mid_ms(event: Mapping[str, Any]) -> float:
    return 500.0 * (float(event["start_seconds"]) + float(event["end_seconds"]))


def _pose_summary(observation: Mapping[str, Any]) -> tuple[float, float]:
    points = observation.get("pose_keypoints")
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
        return 0.0, 0.0
    confidence = []
    for point in points[:17]:
        if (
            isinstance(point, Sequence)
            and not isinstance(point, (str, bytes))
            and len(point) >= 3
        ):
            value = float(point[2])
            if math.isfinite(value):
                confidence.append(max(0.0, min(1.0, value)))
    if not confidence:
        return 0.0, 0.0
    return sum(confidence) / len(confidence), sum(v >= 0.25 for v in confidence) / len(confidence)


def _observation_metrics(observation: Mapping[str, Any]) -> dict[str, float]:
    frame_size = observation["frame_size"]
    bbox = observation["bbox"]
    frame_width = max(1.0, float(frame_size[0]))
    frame_height = max(1.0, float(frame_size[1]))
    x1, y1, x2, y2 = (float(value) for value in bbox)
    pose_mean, pose_visible = _pose_summary(observation)
    return {
        "bbox_width": max(0.0, x2 - x1) / frame_width,
        "bbox_height": max(0.0, y2 - y1) / frame_height,
        "bbox_bottom": y2 / frame_height,
        "detector_confidence": float(observation["detection_confidence"]),
        "pose_mean_confidence": pose_mean,
        "pose_visible_fraction": pose_visible,
    }


def _nearest(
    observations: Sequence[Mapping[str, Any]],
    target_ms: float,
) -> Mapping[str, Any] | None:
    if not observations:
        return None
    row = min(
        observations,
        key=lambda value: abs(float(value["timestamp_ms"]) - target_ms),
    )
    if abs(float(row["timestamp_ms"]) - target_ms) > NEAREST_TOLERANCE_MS:
        return None
    return row


def _track_gap_ms(observations: Sequence[Mapping[str, Any]]) -> float | None:
    by_track: dict[int, list[float]] = defaultdict(list)
    for row in observations:
        by_track[int(row["local_track_id"])].append(float(row["timestamp_ms"]))
    gaps = []
    for timestamps in by_track.values():
        ordered = sorted(set(timestamps))
        gaps.extend(
            right - left
            for left, right in zip(ordered, ordered[1:])
            if right > left
        )
    return max(gaps) if gaps else None


def _scene_peak_people(
    observations: Sequence[Mapping[str, Any]],
    *,
    center_ms: float,
) -> dict[str, int]:
    counts: dict[tuple[str, int], int] = defaultdict(int)
    for row in observations:
        timestamp = float(row["timestamp_ms"])
        if abs(timestamp - center_ms) > WINDOW_MS:
            continue
        counts[(str(row["camera_role"]), int(row["frame_index"]))] += 1
    result = {}
    for role in ("inside", "outside"):
        result[role] = max(
            (count for (local_role, _frame), count in counts.items() if local_role == role),
            default=0,
        )
    result["either"] = max(result.values(), default=0)
    return result


def _subject_profile(
    *,
    observations: Sequence[Mapping[str, Any]],
    center_ms: float,
    direction: str,
    track_ids: Mapping[str, Iterable[int]],
) -> dict[str, Any]:
    source_role, destination_role = _source_destination(direction)
    role_rows: dict[str, list[Mapping[str, Any]]] = {}
    for role in ("inside", "outside"):
        identifiers = {int(value) for value in track_ids.get(role, ())}
        role_rows[role] = sorted(
            (
                row
                for row in observations
                if str(row["camera_role"]) == role
                and int(row["local_track_id"]) in identifiers
                and abs(float(row["timestamp_ms"]) - center_ms) <= WINDOW_MS
            ),
            key=lambda row: float(row["timestamp_ms"]),
        )

    trajectories: dict[str, Any] = {}
    for role in ("inside", "outside"):
        rows = role_rows[role]
        points = []
        for offset in OFFSETS_MS:
            row = _nearest(rows, center_ms + offset)
            points.append(
                {
                    "offset_ms": offset,
                    "present": row is not None,
                    "metrics": None if row is None else _observation_metrics(row),
                }
            )
        trajectories[role] = {
            "track_ids": sorted({int(row["local_track_id"]) for row in rows}),
            "observations": len(rows),
            "first_relative_ms": (
                None if not rows else float(rows[0]["timestamp_ms"]) - center_ms
            ),
            "last_relative_ms": (
                None if not rows else float(rows[-1]["timestamp_ms"]) - center_ms
            ),
            "max_same_track_gap_ms": _track_gap_ms(rows),
            "trajectory": points,
        }

    source_rows = role_rows[source_role]
    destination_rows = role_rows[destination_role]
    return {
        "source_role": source_role,
        "destination_role": destination_role,
        "source_track_count": len({int(row["local_track_id"]) for row in source_rows}),
        "destination_track_count": len(
            {int(row["local_track_id"]) for row in destination_rows}
        ),
        "source_last_relative_ms": (
            None if not source_rows else float(source_rows[-1]["timestamp_ms"]) - center_ms
        ),
        "destination_first_relative_ms": (
            None
            if not destination_rows
            else float(destination_rows[0]["timestamp_ms"]) - center_ms
        ),
        "scene_peak_people": _scene_peak_people(observations, center_ms=center_ms),
        "roles": trajectories,
    }


def _mapped_real_session(
    meta: Mapping[str, Any],
) -> tuple[dict[str, Any], Any]:
    truth_path = ROOT / str(meta["ground_truth"])
    trace_dir = ROOT / str(meta["trace_dir"])
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    timing = _timing_report(truth)
    normalize_legacy = False
    if not timing.get("cross_camera_timing_usable"):
        if str(timing.get("mode")) != "legacy_normalized_position":
            raise RuntimeError(
                f"reviewed session has unusable cross-camera timing: {meta['session_id']}"
            )
        normalize_legacy = True
    tape, _bindings = _combined_recorded_runtime_tape(
        trace_dir=trace_dir,
        truth=truth,
        normalize_legacy_to_master=normalize_legacy,
    )
    replay_report = json.loads((trace_dir / "report.json").read_text(encoding="utf-8"))
    if replay_report.get("origin") == "recorded_person_metadata":
        inside = sorted(
            (sample for sample in tape.camera_samples if sample.slot_id == "A"),
            key=lambda sample: sample.frame_index,
        )
        truth = map_reviewed_intervals_to_capture_time(
            truth,
            [sample.timestamp_ms / 1_000.0 for sample in inside],
        )
    return truth, tape


def _fragment_track_ids(event: Mapping[str, Any]) -> dict[str, set[int]]:
    output: dict[str, set[int]] = defaultdict(set)
    details = event.get("details")
    details = details if isinstance(details, Mapping) else {}
    for fragment in details.get("track_fragments") or ():
        if not isinstance(fragment, Mapping):
            continue
        camera = str(fragment.get("camera") or "")
        track_id = fragment.get("track_id")
        if camera in {"inside", "outside"} and isinstance(track_id, int):
            output[camera].add(int(track_id))
    return output


def _close_neighbor(event: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> bool:
    center = _event_mid_ms(event)
    return any(
        str(other["event_id"]) != str(event["event_id"])
        and abs(center - _event_mid_ms(other)) <= 3_000.0
        for other in events
    )


def _real_candidates() -> tuple[list[dict[str, Any]], dict[str, tuple[dict[str, Any], Any]]]:
    report = json.loads(REAL_REPORT.read_text(encoding="utf-8"))
    manifest = json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
    meta_by_session = {
        str(row["session_id"]): row for row in manifest.get("sessions", ())
    }
    session_cache: dict[str, tuple[dict[str, Any], Any]] = {}

    def session(session_id: str) -> tuple[dict[str, Any], Any]:
        value = session_cache.get(session_id)
        if value is None:
            value = _mapped_real_session(meta_by_session[session_id])
            session_cache[session_id] = value
        return value

    candidates = []
    for row in report.get("sessions", ()):
        session_id = str(row["session_id"])
        missed = tuple(row.get("missed_truth_event_ids") or ())
        if not missed:
            continue
        truth, tape = session(session_id)
        events = tuple(truth.get("events") or ())
        by_id = {str(event["event_id"]): event for event in events}
        for event_id in missed:
            event = by_id[str(event_id)]
            track_ids = _fragment_track_ids(event)
            profile = _subject_profile(
                observations=tape.observations,
                center_ms=_event_mid_ms(event),
                direction=str(event["direction"]),
                track_ids=track_ids,
            )
            candidates.append(
                {
                    "session_id": session_id,
                    "event_id": str(event_id),
                    "direction": str(event["direction"]),
                    "close_neighbor": _close_neighbor(event, events),
                    "repeated_session": len(events) >= 3,
                    "one_view": len([role for role, ids in track_ids.items() if ids]) < 2,
                    "fragmented": any(len(ids) > 1 for ids in track_ids.values()),
                    "profile": profile,
                }
            )
    return candidates, session_cache


def _select_real_windows(
    candidates: Sequence[dict[str, Any]],
    session_cache: dict[str, tuple[dict[str, Any], Any]],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used_keys: set[tuple[str, str]] = set()

    def add(rows: Sequence[dict[str, Any]], count: int, *, unique_sessions: bool = False) -> None:
        existing_sessions = {row["session_id"] for row in selected}
        ordered = sorted(
            rows,
            key=lambda row: (
                -int(row["profile"]["scene_peak_people"]["either"]),
                str(row["session_id"]),
                str(row["event_id"]),
            ),
        )
        if unique_sessions:
            preferred = [row for row in ordered if row["session_id"] not in existing_sessions]
            ordered = [*preferred, *ordered]
        for row in ordered:
            key = (str(row["session_id"]), str(row["event_id"]))
            if key in used_keys:
                continue
            selected.append(deepcopy(row))
            used_keys.add(key)
            if sum(
                1
                for value in selected
                if value.get("selection_group") == row.get("selection_group")
            ) >= count:
                return

    close_dense = [
        dict(row, selection_group="close_dense_exit")
        for row in candidates
        if row["direction"] == "exit"
        and row["close_neighbor"]
        and row["profile"]["scene_peak_people"]["either"] >= 5
    ]
    add(close_dense, 5, unique_sessions=True)

    isolated_dense = [
        dict(row, selection_group="isolated_dense_exit")
        for row in candidates
        if row["direction"] == "exit"
        and not row["close_neighbor"]
        and row["profile"]["scene_peak_people"]["either"] >= 5
    ]
    add(isolated_dense, 2, unique_sessions=True)

    one_view = [
        dict(row, selection_group="one_view_exit")
        for row in candidates
        if row["direction"] == "exit" and row["one_view"]
    ]
    add(one_view, 1)

    fragmented = [
        dict(row, selection_group="fragmented_entry")
        for row in candidates
        if row["direction"] == "entry" and row["fragmented"]
    ]
    add(fragmented, 1)

    # One reviewed hard-negative crowd interval protects the precision side of
    # the diagnosis. Select the highest-population interval deterministically.
    manifest = json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
    negative_rows = []
    for meta in manifest.get("sessions", ()):
        session_id = str(meta["session_id"])
        value = session_cache.get(session_id)
        if value is None:
            truth_path = ROOT / str(meta["ground_truth"])
            raw_truth = json.loads(truth_path.read_text(encoding="utf-8"))
            if not raw_truth.get("hard_negative_intervals"):
                continue
            value = _mapped_real_session(meta)
            session_cache[session_id] = value
        truth, tape = value
        for index, interval in enumerate(truth.get("hard_negative_intervals") or ()):
            center_ms = _event_mid_ms(interval)
            peak = _scene_peak_people(tape.observations, center_ms=center_ms)
            negative_rows.append(
                {
                    "session_id": session_id,
                    "event_id": f"hard-negative-{index}",
                    "direction": "none",
                    "close_neighbor": False,
                    "repeated_session": False,
                    "one_view": False,
                    "fragmented": False,
                    "selection_group": "hard_negative_crowd",
                    "description": str(interval.get("description") or ""),
                    "profile": {
                        "scene_peak_people": peak,
                        "source_role": None,
                        "destination_role": None,
                        "source_track_count": None,
                        "destination_track_count": None,
                        "source_last_relative_ms": None,
                        "destination_first_relative_ms": None,
                        "roles": {},
                    },
                }
            )
    add(negative_rows, 1)

    if len(selected) != 10:
        raise RuntimeError(f"diagnosis selector produced {len(selected)} windows, expected 10")
    return selected


def _synthetic_items() -> tuple[Any, ...]:
    items = build_curriculum(
        split="observation-sequence-fidelity",
        counts=SYNTHETIC_COUNTS,
        base_seed=SYNTHETIC_SEED,
    )
    if len(items) != 10:
        raise RuntimeError(f"synthetic fidelity census expected 10 worlds, got {len(items)}")
    return tuple(
        training._apply_source_fps_domain_randomization(item, (15.0, 20.0, 30.0))
        for item in items
    )


def _actor_track_ids(build: Any, actor_id: str) -> dict[str, set[int]]:
    output: dict[str, set[int]] = defaultdict(set)
    for sample in build.samples:
        if str(sample.actor_id) != str(actor_id):
            continue
        output[str(sample.camera_role)].add(int(sample.local_track_id))
    return output


def _synthetic_profiles() -> list[dict[str, Any]]:
    output = []
    for item in _synthetic_items():
        build = samples_for_world(item, start_observe_seconds=1.0)
        if build.tape is None:
            raise RuntimeError("synthetic fidelity world did not retain RuntimeTape")
        truth = [
            event
            for event in _truth_events(item)
            if event.key in build.observable_event_keys and event.direction == "exit"
        ]
        if not truth:
            truth = [
                event
                for event in _truth_events(item)
                if event.key in build.observable_event_keys
            ]
        if not truth:
            raise RuntimeError(f"synthetic world has no observable truth: {item.world.world_id}")

        all_truth = list(_truth_events(item))
        def nearest_neighbor_ms(event: Any) -> float:
            return min(
                (
                    abs(float(event.timestamp_ms) - float(other.timestamp_ms))
                    for other in all_truth
                    if other.key != event.key
                ),
                default=float("inf"),
            )

        chosen = min(
            truth,
            key=lambda event: (
                nearest_neighbor_ms(event),
                float(event.timestamp_ms),
                str(event.actor_id),
            ),
        )
        track_ids = _actor_track_ids(build, str(chosen.actor_id))
        profile = _subject_profile(
            observations=build.tape.observations,
            center_ms=float(chosen.timestamp_ms),
            direction=str(chosen.direction),
            track_ids=track_ids,
        )
        output.append(
            {
                "world_id": str(item.world.world_id),
                "family": str(item.family),
                "seed": int(item.world.seed),
                "truth_direction": str(chosen.direction),
                "truth_timestamp_ms": float(chosen.timestamp_ms),
                "nearest_truth_ms": (
                    None
                    if not math.isfinite(nearest_neighbor_ms(chosen))
                    else nearest_neighbor_ms(chosen)
                ),
                "profile": profile,
            }
        )
    return output


def _median(values: Iterable[float | int | None]) -> float | None:
    clean = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return None if not clean else float(median(clean))


def _trajectory_value(
    profile: Mapping[str, Any],
    *,
    role: str,
    offset_ms: float,
    metric: str,
) -> float | None:
    rows = profile.get("roles", {}).get(role, {}).get("trajectory", ())
    for row in rows:
        if abs(float(row["offset_ms"]) - offset_ms) > 1e-9:
            continue
        metrics = row.get("metrics")
        return None if not isinstance(metrics, Mapping) else float(metrics[metric])
    return None


def _aggregate(profiles: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "windows": len(profiles),
        "scene_peak_people_median": _median(
            profile["scene_peak_people"]["either"] for profile in profiles
        ),
        "source_track_count_median": _median(
            profile.get("source_track_count") for profile in profiles
        ),
        "destination_track_count_median": _median(
            profile.get("destination_track_count") for profile in profiles
        ),
        "source_last_relative_ms_median": _median(
            profile.get("source_last_relative_ms") for profile in profiles
        ),
        "destination_first_relative_ms_median": _median(
            profile.get("destination_first_relative_ms") for profile in profiles
        ),
        "trajectory": {},
    }
    for logical_role in ("source", "destination"):
        role_rows = []
        for offset in OFFSETS_MS:
            row: dict[str, Any] = {"offset_ms": offset}
            for metric in (
                "bbox_width",
                "bbox_height",
                "detector_confidence",
                "pose_mean_confidence",
                "pose_visible_fraction",
            ):
                values = []
                present = 0
                for profile in profiles:
                    role = profile.get(f"{logical_role}_role")
                    if role not in {"inside", "outside"}:
                        continue
                    value = _trajectory_value(
                        profile, role=str(role), offset_ms=offset, metric=metric
                    )
                    if value is not None:
                        present += 1
                        values.append(value)
                row[f"{metric}_median"] = _median(values)
                if metric == "bbox_width":
                    row["support_fraction"] = (
                        present / len(profiles) if profiles else 0.0
                    )
            role_rows.append(row)
        result["trajectory"][logical_role] = role_rows
    return result


def _derived_shape(aggregate: Mapping[str, Any]) -> dict[str, Any]:
    rows = aggregate["trajectory"]["source"]
    by_offset = {float(row["offset_ms"]): row for row in rows}
    early = by_offset[-1500.0]
    center = by_offset[0.0]

    def delta(metric: str) -> float | None:
        left = early.get(f"{metric}_median")
        right = center.get(f"{metric}_median")
        if left is None or right is None:
            return None
        return float(right) - float(left)

    def ratio(metric: str) -> float | None:
        left = early.get(f"{metric}_median")
        right = center.get(f"{metric}_median")
        if left is None or right is None or abs(float(left)) < 1e-9:
            return None
        return float(right) / float(left)

    return {
        "source_width_center_over_minus1500": ratio("bbox_width"),
        "source_height_center_over_minus1500": ratio("bbox_height"),
        "source_confidence_center_minus_minus1500": delta("detector_confidence"),
        "source_pose_center_minus_minus1500": delta("pose_mean_confidence"),
        "destination_first_relative_ms_median": aggregate.get(
            "destination_first_relative_ms_median"
        ),
        "source_last_relative_ms_median": aggregate.get(
            "source_last_relative_ms_median"
        ),
        "scene_peak_people_median": aggregate.get("scene_peak_people_median"),
    }


def _difference(real: Mapping[str, Any], synthetic: Mapping[str, Any]) -> dict[str, Any]:
    output = {}
    for key in sorted(set(real) | set(synthetic)):
        left = real.get(key)
        right = synthetic.get(key)
        output[key] = {
            "real": left,
            "synthetic": right,
            "synthetic_minus_real": (
                None if left is None or right is None else float(right) - float(left)
            ),
        }
    return output


def _normalized_source_width(profile: Mapping[str, Any]) -> dict[float, float | None]:
    role = profile.get("source_role")
    if role not in {"inside", "outside"}:
        return {offset: None for offset in OFFSETS_MS}
    points = {
        float(row["offset_ms"]): row
        for row in profile.get("roles", {}).get(str(role), {}).get("trajectory", ())
    }
    base_row = points.get(-1500.0)
    base_metrics = None if base_row is None else base_row.get("metrics")
    if not isinstance(base_metrics, Mapping):
        return {offset: None for offset in OFFSETS_MS}
    base = float(base_metrics["bbox_width"])
    if base <= 1e-9:
        return {offset: None for offset in OFFSETS_MS}
    output: dict[float, float | None] = {}
    for offset in OFFSETS_MS:
        row = points.get(float(offset))
        metrics = None if row is None else row.get("metrics")
        output[offset] = (
            None
            if not isinstance(metrics, Mapping)
            else float(metrics["bbox_width"]) / base
        )
    return output


def _normalized_width_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    series = [_normalized_source_width(row["profile"]) for row in rows]
    trajectory = []
    for offset in OFFSETS_MS:
        values = [
            float(local[offset])
            for local in series
            if local.get(offset) is not None
        ]
        trajectory.append(
            {
                "offset_ms": offset,
                "supported_windows": len(values),
                "median_width_over_minus1500": _median(values),
            }
        )
    return {
        "windows": len(rows),
        "scene_peak_people_median": _median(
            row["profile"]["scene_peak_people"]["either"] for row in rows
        ),
        "trajectory": trajectory,
    }


def _targeted_sequence_comparison(
    selected_real: Sequence[Mapping[str, Any]],
    synthetic: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    real_dense = [
        row
        for row in selected_real
        if row["selection_group"] in {"close_dense_exit", "isolated_dense_exit"}
    ]
    synthetic_dense = [
        row for row in synthetic if row["family"] == "dense_crowd"
    ]
    synthetic_tangential = [
        row for row in synthetic if row["family"] == "tangential_edge_transfer"
    ]
    return {
        "metric": (
            "Subject source-box width at each relative time divided by that "
            "same window's width at -1500 ms. This avoids comparing different "
            "support populations at different offsets."
        ),
        "real_dense_exit_misses": _normalized_width_summary(real_dense),
        "synthetic_dense_crowd": _normalized_width_summary(synthetic_dense),
        "synthetic_tangential_edge_transfer": _normalized_width_summary(
            synthetic_tangential
        ),
        "diagnosis": (
            "The selected reviewed dense exit misses narrow gradually toward the "
            "handoff, while fresh dense synthetic crossings typically broaden "
            "before narrowing late. The sparse tangential family has the intended "
            "edge-transfer geometry but does not carry dense scene context. This "
            "supports testing the combination of tangential source geometry with "
            "crowded/close activity before more Passage readout changes."
        ),
    }


def _run() -> dict[str, Any]:
    if sha256_file(P065) != EXPECTED_P065_SHA256:
        raise RuntimeError("P065 changed before sequence-fidelity diagnosis")
    if sha256_file(REAL_REPORT) != EXPECTED_REAL_REPORT_SHA256:
        raise RuntimeError("accepted P065 real diagnosis report changed")
    if sha256_file(REAL_MANIFEST) != EXPECTED_REAL_MANIFEST_SHA256:
        raise RuntimeError("reviewed-real manifest changed")
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")

    candidates, session_cache = _real_candidates()
    selected = _select_real_windows(candidates, session_cache)
    miss_profiles = [
        row["profile"] for row in selected if row["selection_group"] != "hard_negative_crowd"
    ]
    real_aggregate = _aggregate(miss_profiles)

    with exclusive_heavy_job(ROOT, action="observation-sequence-fidelity-census"):
        synthetic = _synthetic_profiles()
    synthetic_aggregate = _aggregate([row["profile"] for row in synthetic])

    miss_census = {
        "misses": len(candidates),
        "exit_misses": sum(row["direction"] == "exit" for row in candidates),
        "entry_misses": sum(row["direction"] == "entry" for row in candidates),
        "close_neighbor_within_3000ms": sum(row["close_neighbor"] for row in candidates),
        "repeated_session": sum(row["repeated_session"] for row in candidates),
        "one_view": sum(row["one_view"] for row in candidates),
        "fragmented_same_camera": sum(row["fragmented"] for row in candidates),
        "scene_peak_people_ge_3": sum(
            row["profile"]["scene_peak_people"]["either"] >= 3 for row in candidates
        ),
        "scene_peak_people_ge_5": sum(
            row["profile"]["scene_peak_people"]["either"] >= 5 for row in candidates
        ),
    }
    result = {
        "schema_version": 1,
        "kind": "passage_observation_sequence_fidelity_census",
        "date": "2026-11-04",
        "decision": "diagnosis_only_no_model_selection",
        "policy": (
            "Reviewed real labels select and describe diagnosis windows only. They do not "
            "set synthetic generator parameters, model weights, epochs, thresholds, decoder "
            "settings, or acceptance criteria. Synthetic actor identity is scorer-only after "
            "the RuntimeTape exists."
        ),
        "bindings": {
            "p065_sha256": sha256_file(P065),
            "real_report": {
                "path": str(REAL_REPORT.relative_to(ROOT)),
                "sha256": sha256_file(REAL_REPORT),
            },
            "real_manifest": {
                "path": str(REAL_MANIFEST.relative_to(ROOT)),
                "sha256": sha256_file(REAL_MANIFEST),
            },
            "helper_sha256": sha256_file(Path(__file__)),
        },
        "real_miss_census": miss_census,
        "real_selection_policy": {
            "windows": 10,
            "groups": {
                "close_dense_exit": 5,
                "isolated_dense_exit": 2,
                "one_view_exit": 1,
                "fragmented_entry": 1,
                "hard_negative_crowd": 1,
            },
            "ordering": (
                "Within each group, highest anonymous scene population first, then "
                "session/event id; prefer a new session for dense groups."
            ),
        },
        "selected_real_windows": selected,
        "synthetic_protocol": {
            "seed": SYNTHETIC_SEED,
            "worlds": 10,
            "counts": {
                "dense_crowd": 4,
                "multi_crossing": 2,
                "local_multiplicity": 2,
                "continuous_stream": 1,
                "tangential_edge_transfer": 1,
            },
            "source_fps": [15.0, 20.0, 30.0],
            "selection_per_world": (
                "One observable exit (fallback any observable truth) with the smallest "
                "distance to another truth event; scorer identity selects its anonymous "
                "camera-local fragments only after runtime observations are built."
            ),
        },
        "synthetic_windows": synthetic,
        "real_miss_sequence_aggregate": real_aggregate,
        "synthetic_sequence_aggregate": synthetic_aggregate,
        "shape_comparison": _difference(
            _derived_shape(real_aggregate),
            _derived_shape(synthetic_aggregate),
        ),
        "targeted_sequence_comparison": _targeted_sequence_comparison(
            selected,
            synthetic,
        ),
        "interpretation_limit": (
            "This is a diagnosis census, not a distribution-matching objective. A large gap "
            "may justify investigating a generic physical/perception cause. It must not be "
            "optimized directly against these reviewed windows."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    lower_current_process_priority()
    result = _run()
    print(
        json.dumps(
            {
                "result": str(RESULT),
                "real_miss_census": result["real_miss_census"],
                "selected_real_windows": [
                    {
                        "session_id": row["session_id"],
                        "event_id": row["event_id"],
                        "group": row["selection_group"],
                        "scene_peak_people": row["profile"]["scene_peak_people"],
                    }
                    for row in result["selected_real_windows"]
                ],
                "synthetic_families": [
                    row["family"] for row in result["synthetic_windows"]
                ],
                "shape_comparison": result["shape_comparison"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
