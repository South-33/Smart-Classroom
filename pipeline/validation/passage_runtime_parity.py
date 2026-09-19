"""Deterministic full-runtime parity probe for the active Passage pilot.

This tool feeds synthetic, identity-free tracker lifecycle observations through
PassagePilotRuntime. It never opens camera recordings or prospective candidate
output. The production qualification wrapper must still keep the sealed
production checkpoint behind the frozen accuracy gate.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

from smartcampus.passage.pilot_runtime import PassagePilotRuntime  # noqa: E402
from smartcampus.passage.track_sequence import parameter_count  # noqa: E402
from smartcampus.types import PersonTrack  # noqa: E402


SCHEMA_VERSION = 1
PROBE_ID = "passage-pilot-runtime-parity-v1"
FRAME_SIZE = (1920, 1080)
DEFAULT_PROBABILITY_TOLERANCE = 2e-5


def _resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _track(
    track_id: int,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    confidence: float,
    pose_shift: float = 0.0,
) -> PersonTrack:
    return PersonTrack(
        track_id=int(track_id),
        bbox=(int(x), int(y), int(x + width), int(y + height)),
        confidence=float(confidence),
        pose_keypoints=tuple(
            (
                float(x + width * (0.22 + 0.03 * (index % 5)) + pose_shift),
                float(y + height * (0.15 + 0.045 * index) + pose_shift * 0.4),
                float(0.55 + 0.02 * (index % 7)),
            )
            for index in range(17)
        ),
    )


def _lifecycle(
    *,
    active: Sequence[int] = (),
    lost: Sequence[int] = (),
) -> dict[str, list[int]]:
    return {
        "active_track_ids": [int(value) for value in active],
        "lost_track_ids": [int(value) for value in lost],
    }


def _observe(
    runtime: PassagePilotRuntime,
    *,
    slot_id: str,
    camera_role: str,
    timestamp_ms: float,
    frame_index: int,
    tracks: Sequence[PersonTrack] = (),
    active: Sequence[int] = (),
    lost: Sequence[int] = (),
) -> None:
    runtime.observe_stream(
        slot_id=slot_id,
        camera_role=camera_role,
        timestamp_ms=float(timestamp_ms),
        frame_index=int(frame_index),
        frame_size=FRAME_SIZE,
        person_tracks=tuple(tracks),
        tracker_lifecycle=_lifecycle(active=active, lost=lost),
    )


def _scenario(runtime: PassagePilotRuntime) -> None:
    """Exercise starts, motion, lost membership, retirement, and settlement."""

    _observe(runtime, slot_id="A", camera_role="inside", timestamp_ms=0.0, frame_index=0)
    _observe(runtime, slot_id="B", camera_role="outside", timestamp_ms=0.0, frame_index=0)

    for step in range(1, 15):
        timestamp = float(step * 100)

        a_tracks: list[PersonTrack] = []
        a_active: list[int] = []
        a_lost: list[int] = []
        if 1 <= step <= 12:
            a_tracks.append(
                _track(
                    11,
                    x=150 + step * 13,
                    y=205 - step * 2,
                    width=120 + step * 2,
                    height=310 + step * 7,
                    confidence=0.91 - step * 0.004,
                    pose_shift=step * 0.7,
                )
            )
            a_active.append(11)
        elif step == 13:
            a_lost.append(11)
        if 4 <= step <= 14:
            local = step - 4
            a_tracks.append(
                _track(
                    31,
                    x=620 - local * 9,
                    y=250 + local * 2,
                    width=95 + local,
                    height=255 + local * 3,
                    confidence=0.78 + local * 0.006,
                    pose_shift=-local * 0.35,
                )
            )
            a_active.append(31)
        _observe(
            runtime,
            slot_id="A",
            camera_role="inside",
            timestamp_ms=timestamp,
            frame_index=step,
            tracks=a_tracks,
            active=a_active,
            lost=a_lost,
        )

        b_tracks: list[PersonTrack] = []
        b_active: list[int] = []
        if 2 <= step <= 14:
            local = step - 2
            b_tracks.append(
                _track(
                    22,
                    x=1110 - local * 18,
                    y=170 + local * 4,
                    width=105 + local * 4,
                    height=280 + local * 10,
                    confidence=0.88 - local * 0.003,
                    pose_shift=local * 0.45,
                )
            )
            b_active.append(22)
        if 5 <= step <= 11:
            local = step - 5
            b_tracks.append(
                _track(
                    42,
                    x=420 + local * 5,
                    y=300 - local * 3,
                    width=150 - local * 3,
                    height=330 - local * 5,
                    confidence=0.70 + local * 0.01,
                    pose_shift=local * 0.25,
                )
            )
            b_active.append(42)
        _observe(
            runtime,
            slot_id="B",
            camera_role="outside",
            timestamp_ms=timestamp,
            frame_index=step,
            tracks=b_tracks,
            active=b_active,
        )
        runtime.advance(timestamp)

    _observe(
        runtime,
        slot_id="A",
        camera_role="inside",
        timestamp_ms=1500.0,
        frame_index=15,
    )
    _observe(
        runtime,
        slot_id="B",
        camera_role="outside",
        timestamp_ms=1500.0,
        frame_index=15,
    )
    runtime.advance(5_000.0)


def _canonical_decision(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "slot_id": str(row.get("slot_id") or ""),
        "camera_role": str(row.get("camera_role") or ""),
        "local_track_id": int(row.get("local_track_id") or 0),
        "boundary": str(row.get("boundary") or ""),
        "evidence_timestamp_ms": float(row.get("evidence_timestamp_ms") or 0.0),
        "decision_timestamp_ms": float(row.get("decision_timestamp_ms") or 0.0),
        "evidence_frame_index": int(row.get("evidence_frame_index") or 0),
        "decision_frame_index": int(row.get("decision_frame_index") or 0),
        "sequence_steps": int(row.get("sequence_steps") or 0),
        "prediction": int(row.get("prediction") or 0),
        "prediction_name": str(row.get("prediction_name") or ""),
        "crossing_probability": float(row.get("crossing_probability") or 0.0),
    }


def _canonical_endpoint(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    return {
        "slot_id": str(value.get("slot_id") or ""),
        "camera_role": str(value.get("camera_role") or ""),
        "local_track_id": int(value.get("local_track_id") or 0),
        "boundary": str(value.get("boundary") or ""),
        "endpoint": str(value.get("endpoint") or ""),
        "direction": str(value.get("direction") or ""),
        "evidence_timestamp_ms": float(value.get("evidence_timestamp_ms") or 0.0),
        "decision_timestamp_ms": float(value.get("decision_timestamp_ms") or 0.0),
        "evidence_frame_index": int(value.get("evidence_frame_index") or 0),
        "decision_frame_index": int(value.get("decision_frame_index") or 0),
        "crossing_probability": float(value.get("crossing_probability") or 0.0),
    }


def _canonical_event(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "direction": str(row.get("direction") or ""),
        "status": str(row.get("status") or ""),
        "timestamp_ms": float(row.get("timestamp_ms") or 0.0),
        "emitted_at_ms": float(row.get("emitted_at_ms") or 0.0),
        "confidence": float(row.get("confidence") or 0.0),
        "reason": str(row.get("reason") or ""),
        "settlement": str(row.get("settlement") or ""),
        "source": _canonical_endpoint(row.get("source")),
        "arrival": _canonical_endpoint(row.get("arrival")),
        "evidence_ids": [str(value) for value in row.get("evidence_ids") or []],
    }


def run_probe(
    *,
    model_path: str | Path,
    candidate_id: str = "parity-probe",
) -> dict[str, Any]:
    model = _resolve(model_path)
    runtime = PassagePilotRuntime(
        model_path=model,
        run_id=PROBE_ID,
        candidate_id=candidate_id,
    )
    _scenario(runtime)
    snapshot = runtime.snapshot()
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "passage-runtime-parity-probe",
        "probe_id": PROBE_ID,
        "model": {
            "path": str(model),
            "sha256": runtime.model_sha256,
            "candidate_id": runtime.candidate_id,
            "parameters": parameter_count(runtime.model),
            "checkpoint_schema_version": runtime.checkpoint_metadata.get("schema_version"),
            "decision_head": runtime.checkpoint_metadata.get("decision_head"),
            "hidden_size": runtime.checkpoint_metadata.get("hidden_size"),
        },
        "runtime_policy": dict(snapshot.get("policy") or {}),
        "scenario": {
            "frame_size": list(FRAME_SIZE),
            "identity_features_used": False,
            "prospective_media_used": False,
            "camera_pixels_used": False,
        },
        "counts": {
            "decision_history_total": int(snapshot.get("decision_history_total") or 0),
            "positive_decision_total": int(snapshot.get("positive_decision_total") or 0),
            "retirement_total": int(snapshot.get("retirement_total") or 0),
            "event_history_total": int(snapshot.get("event_history_total") or 0),
        },
        "decisions": [
            _canonical_decision(row)
            for row in snapshot.get("recent_decisions") or []
            if isinstance(row, Mapping)
        ],
        "events": [
            _canonical_event(row)
            for row in snapshot.get("events") or []
            if isinstance(row, Mapping)
        ],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
        },
    }


def _compare_number(
    mismatches: list[str],
    *,
    path: str,
    reference: Any,
    candidate: Any,
    tolerance: float,
) -> None:
    try:
        left = float(reference)
        right = float(candidate)
    except (TypeError, ValueError):
        mismatches.append(f"{path}: non-numeric values {reference!r} vs {candidate!r}")
        return
    if not math.isfinite(left) or not math.isfinite(right):
        if left != right:
            mismatches.append(f"{path}: {left!r} != {right!r}")
        return
    if abs(left - right) > tolerance:
        mismatches.append(
            f"{path}: {left:.9g} vs {right:.9g} exceeds tolerance {tolerance:.9g}"
        )


def _compare_mapping(
    mismatches: list[str],
    *,
    path: str,
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    probability_tolerance: float,
) -> None:
    probability_keys = {"crossing_probability", "confidence"}
    exact_number_keys = {
        "evidence_timestamp_ms",
        "decision_timestamp_ms",
        "timestamp_ms",
        "emitted_at_ms",
    }
    if set(reference) != set(candidate):
        mismatches.append(
            f"{path}: key sets differ reference={sorted(reference)} candidate={sorted(candidate)}"
        )
        return
    for key in reference:
        left = reference[key]
        right = candidate[key]
        child = f"{path}.{key}"
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            _compare_mapping(
                mismatches,
                path=child,
                reference=left,
                candidate=right,
                probability_tolerance=probability_tolerance,
            )
        elif isinstance(left, list) and isinstance(right, list):
            if left != right:
                mismatches.append(f"{child}: {left!r} != {right!r}")
        elif key in probability_keys:
            _compare_number(
                mismatches,
                path=child,
                reference=left,
                candidate=right,
                tolerance=probability_tolerance,
            )
        elif key in exact_number_keys:
            _compare_number(
                mismatches,
                path=child,
                reference=left,
                candidate=right,
                tolerance=1e-9,
            )
        elif left != right:
            mismatches.append(f"{child}: {left!r} != {right!r}")


def compare_probes(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    probability_tolerance: float = DEFAULT_PROBABILITY_TOLERANCE,
) -> dict[str, Any]:
    if probability_tolerance < 0.0 or not math.isfinite(probability_tolerance):
        raise ValueError("probability_tolerance must be finite and non-negative")
    mismatches: list[str] = []
    for label, probe in (("reference", reference), ("candidate", candidate)):
        if int(probe.get("schema_version") or 0) != SCHEMA_VERSION:
            mismatches.append(f"{label}.schema_version is not {SCHEMA_VERSION}")
        if str(probe.get("mode") or "") != "passage-runtime-parity-probe":
            mismatches.append(f"{label}.mode is not passage-runtime-parity-probe")
        if str(probe.get("probe_id") or "") != PROBE_ID:
            mismatches.append(f"{label}.probe_id is not {PROBE_ID}")

    reference_model = reference.get("model")
    candidate_model = candidate.get("model")
    if not isinstance(reference_model, Mapping) or not isinstance(candidate_model, Mapping):
        mismatches.append("model metadata is missing")
    else:
        for key in (
            "sha256",
            "candidate_id",
            "parameters",
            "checkpoint_schema_version",
            "decision_head",
            "hidden_size",
        ):
            if reference_model.get(key) != candidate_model.get(key):
                mismatches.append(
                    f"model.{key}: {reference_model.get(key)!r} != {candidate_model.get(key)!r}"
                )

    if reference.get("runtime_policy") != candidate.get("runtime_policy"):
        mismatches.append("runtime_policy differs")
    if reference.get("scenario") != candidate.get("scenario"):
        mismatches.append("scenario differs")
    if reference.get("counts") != candidate.get("counts"):
        mismatches.append(
            f"counts differ reference={reference.get('counts')!r} candidate={candidate.get('counts')!r}"
        )

    reference_decisions = reference.get("decisions")
    candidate_decisions = candidate.get("decisions")
    if not isinstance(reference_decisions, list) or not isinstance(candidate_decisions, list):
        mismatches.append("decision lists are missing")
    elif len(reference_decisions) != len(candidate_decisions):
        mismatches.append(
            f"decision count differs {len(reference_decisions)} != {len(candidate_decisions)}"
        )
    else:
        for index, (left, right) in enumerate(zip(reference_decisions, candidate_decisions)):
            if not isinstance(left, Mapping) or not isinstance(right, Mapping):
                mismatches.append(f"decisions[{index}] is not an object")
                continue
            _compare_mapping(
                mismatches,
                path=f"decisions[{index}]",
                reference=left,
                candidate=right,
                probability_tolerance=probability_tolerance,
            )

    reference_events = reference.get("events")
    candidate_events = candidate.get("events")
    if not isinstance(reference_events, list) or not isinstance(candidate_events, list):
        mismatches.append("event lists are missing")
    elif len(reference_events) != len(candidate_events):
        mismatches.append(
            f"event count differs {len(reference_events)} != {len(candidate_events)}"
        )
    else:
        for index, (left, right) in enumerate(zip(reference_events, candidate_events)):
            if not isinstance(left, Mapping) or not isinstance(right, Mapping):
                mismatches.append(f"events[{index}] is not an object")
                continue
            _compare_mapping(
                mismatches,
                path=f"events[{index}]",
                reference=left,
                candidate=right,
                probability_tolerance=probability_tolerance,
            )

    return {
        "schema_version": 1,
        "mode": "passage-runtime-parity-comparison",
        "probe_id": PROBE_ID,
        "probability_tolerance": probability_tolerance,
        "model_sha256": (
            None if not isinstance(reference_model, Mapping) else reference_model.get("sha256")
        ),
        "reference_environment": reference.get("environment"),
        "candidate_environment": candidate.get("environment"),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "passed": not mismatches,
    }


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _write_or_print(payload: Mapping[str, Any], output: Path | None) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered)
    if output is not None:
        target = _resolve(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic full PassagePilotRuntime parity probe and comparator."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--model", type=Path, required=True)
    probe.add_argument("--candidate-id", default="parity-probe")
    probe.add_argument("--output", type=Path)
    compare = sub.add_parser("compare")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument(
        "--probability-tolerance",
        type=float,
        default=DEFAULT_PROBABILITY_TOLERANCE,
    )
    compare.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.action == "probe":
        result = run_probe(model_path=args.model, candidate_id=args.candidate_id)
    else:
        result = compare_probes(
            _read_json(_resolve(args.reference)),
            _read_json(_resolve(args.candidate)),
            probability_tolerance=args.probability_tolerance,
        )
    _write_or_print(result, args.output)
    if args.action == "compare" and not bool(result["passed"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
