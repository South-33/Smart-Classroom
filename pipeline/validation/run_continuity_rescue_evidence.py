"""Current-tracker gate for any learned body-continuity rescue.

This harness deliberately answers a narrower question than the historical
``run_body_reid_evidence.py`` experiment.  A learned fallback only earns model
evaluation after the *current* production tracker produces a real, geometry-
eligible short fragmentation event that the cheap CPU appearance cue cannot
resolve and later independent face evidence proves the physical identity.

Historical saved track IDs remain useful context, but never promotion evidence.
The first executable checks therefore rerun the current SFSORT on the exact
cached duplicate-spawn failure window and its nearby two-person safety guard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.person.vendor.sfsort import SFSORT


DEFAULT_PLAN = Path("pipeline/validation/continuity_rescue_evidence_plan.json")
DEFAULT_OUTPUT = Path("output/validation/continuity_rescue_evidence.json")
FORBIDDEN_PROMOTION_LINEAGES = {"historical_saved_track_ids", "saved_historical_track_ids"}


def _input_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = ROOT / value
    return value.resolve()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_plan(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping) or int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported continuity-rescue evidence plan")
    if bool(payload.get("qualification_eligible", False)):
        raise ValueError("continuity-rescue development evidence cannot be qualification evidence")
    return payload


def _tracker_settings(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        "high_th": float(raw["track_high_thresh"]),
        "new_track_th": float(raw["new_track_thresh"]),
        "low_th": float(raw["track_low_thresh"]),
        "match_th_first": float(raw["match_th_first"]),
        "match_th_second": float(raw["match_th_second"]),
        "track_first_margin": float(raw.get("track_first_margin", 0.0)),
        "dynamic_tuning": bool(raw.get("dynamic_tuning", False)),
        "marginal_timeout": int(raw.get("marginal_timeout", 45)),
        "central_timeout": int(raw.get("central_timeout", 45)),
        "frame_width": int(raw.get("frame_width", 1920)),
        "frame_height": int(raw.get("frame_height", 1080)),
        "horizontal_margin": raw.get("horizontal_margin"),
        "vertical_margin": raw.get("vertical_margin"),
    }


def replay_tracker(detections_path: Path, tracker_config: Path) -> Mapping[int, tuple[int, ...]]:
    payload = json.loads(detections_path.read_text(encoding="utf-8"))
    frames = payload.get("frames") or {}
    if not frames:
        raise ValueError(f"detection cache contains no frames: {detections_path}")
    tracker = SFSORT(_tracker_settings(tracker_config))
    result: dict[int, tuple[int, ...]] = {}
    final_frame = max(int(key) for key in frames)
    for frame_index in range(final_frame + 1):
        rows = np.asarray(frames.get(str(frame_index), []), dtype=np.float32).reshape(-1, 6)
        tracked = tracker.update(rows[:, :4], rows[:, 4])
        result[frame_index] = tuple(int(item[1]) for item in tracked)
    return result


def evaluate_replay(
    spec: Mapping[str, Any],
    *,
    tracker_config: Path,
    replay_cache: dict[Path, Mapping[int, tuple[int, ...]]],
) -> Mapping[str, Any]:
    detections = _input_path(str(spec.get("detections") or ""))
    if not detections.is_file():
        raise FileNotFoundError(detections)
    observed_sha = sha256(detections)
    expected_sha = str(spec.get("detections_sha256") or "").lower()
    if expected_sha and observed_sha != expected_sha:
        raise ValueError(
            f"continuity-rescue detection fixture hash mismatch: {detections} "
            f"expected {expected_sha}, got {observed_sha}"
        )
    rows = replay_cache.get(detections)
    if rows is None:
        rows = replay_tracker(detections, tracker_config)
        replay_cache[detections] = rows

    start = int(spec["frame_start"])
    end = int(spec["frame_end_exclusive"])
    expected_per_frame = int(spec["expected_active_tracks_per_frame"])
    expected_unique = int(spec["expected_unique_track_ids"])
    counts = [len(rows[index]) for index in range(start, end)]
    ids = sorted({track_id for index in range(start, end) for track_id in rows[index]})
    passed = (
        bool(counts)
        and all(count == expected_per_frame for count in counts)
        and len(ids) == expected_unique
    )
    return {
        "name": str(spec.get("name") or "unnamed"),
        "role": str(spec.get("role") or "regression"),
        "detections": {
            "path": _display_path(detections),
            "sha256": observed_sha,
        },
        "frame_range": [start, end],
        "expected_active_tracks_per_frame": expected_per_frame,
        "expected_unique_track_ids": expected_unique,
        "observed_active_track_counts": counts,
        "observed_unique_track_ids": len(ids),
        "passed": passed,
    }


def promotion_eligible_residuals(items: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    eligible: list[Mapping[str, Any]] = []
    for item in items:
        lineage = str(item.get("tracker_lineage") or "")
        if lineage in FORBIDDEN_PROMOTION_LINEAGES:
            continue
        if lineage != "current_production_tracker":
            continue
        if not bool(item.get("geometry_eligible")):
            continue
        if str(item.get("cpu_appearance_outcome")) not in {"abstained", "wrong_link"}:
            continue
        if str(item.get("truth_source")) != "independent_later_face":
            continue
        eligible.append(item)
    return eligible


def run_evidence(plan_path: Path) -> Mapping[str, Any]:
    plan_path = _input_path(plan_path)
    plan = load_plan(plan_path)
    tracker_config = _input_path(str(plan.get("tracker_config") or ""))
    tracker_source = _input_path(str(plan.get("tracker_source") or ""))
    if not tracker_config.is_file():
        raise FileNotFoundError(tracker_config)
    if not tracker_source.is_file():
        raise FileNotFoundError(tracker_source)

    replay_cache: dict[Path, Mapping[int, tuple[int, ...]]] = {}
    replays = [
        evaluate_replay(item, tracker_config=tracker_config, replay_cache=replay_cache)
        for item in plan.get("current_tracker_replays") or ()
    ]
    residuals = promotion_eligible_residuals(plan.get("current_tracker_residuals") or ())
    negatives = list(plan.get("hard_negative_manifests") or ())
    tracker_regressions_pass = bool(replays) and all(bool(row["passed"]) for row in replays)
    promotion_gate_ready = tracker_regressions_pass and bool(residuals) and bool(negatives)

    return {
        "schema_version": 1,
        "mode": "current_tracker_continuity_rescue_gate",
        "qualification_eligible": False,
        "plan": {"path": _display_path(plan_path), "sha256": sha256(plan_path)},
        "tracker": {
            "config": {"path": _display_path(tracker_config), "sha256": sha256(tracker_config)},
            "source": {"path": _display_path(tracker_source), "sha256": sha256(tracker_source)},
        },
        "current_tracker_replays": replays,
        "historical_context": plan.get("historical_context") or {},
        "summary": {
            "tracker_regressions_pass": tracker_regressions_pass,
            "promotion_eligible_current_tracker_residuals": len(residuals),
            "hard_negative_manifests": len(negatives),
            "promotion_gate_ready": promotion_gate_ready,
            "learned_candidate_should_run": promotion_gate_ready,
            "decision": (
                "evaluate_one_event_triggered_learned_candidate"
                if promotion_gate_ready
                else "keep_learned_continuity_rescue_disabled"
            ),
        },
        "limitations": [
            "Historical saved track IDs are context only and cannot reopen a learned fallback after tracker behavior changed.",
            "A current-tracker residual must be geometry-eligible, unresolved or mislinked by the CPU appearance cue, and independently resolved by later face evidence.",
            "A hard-negative manifest must be frozen before a learned candidate is scored so threshold selection cannot chase the evaluation set.",
            "Passing this development gate would only permit one event-triggered challenger test. It would not qualify production deployment.",
        ],
        "next_required_evidence": (
            []
            if promotion_gate_ready
            else [
                "Freeze at least one face-confirmed residual produced by the current production tracker, including source/candidate crops before recorder retention removes them.",
                "Freeze a geometry-plausible different-person hard-negative manifest from the same current tracker era.",
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_evidence(args.plan)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
