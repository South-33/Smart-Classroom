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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pipeline.validation.run_continuity_rescue_harvest as continuity_harvest
from smartcampus.person.vendor.sfsort import SFSORT


DEFAULT_PLAN = Path("pipeline/validation/continuity_rescue_evidence_plan.json")
DEFAULT_OUTPUT = Path("output/validation/continuity_rescue_evidence.json")
FORBIDDEN_PROMOTION_LINEAGES = {"historical_saved_track_ids", "saved_historical_track_ids"}
HARVEST_MODE = "current_tracker_continuity_rescue_harvest"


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


def verify_frozen_harvest(path: Path) -> Mapping[str, Any]:
    """Validate one harvester report against the immutable files it binds.

    The gate intentionally consumes only aggregate truth from the report.  It
    still re-hashes every frozen file before counting a residual or negative so
    a mutable recorder-side report cannot become promotion evidence by itself.
    """

    path = _input_path(path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping) or int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported continuity-rescue harvest report")
    if str(payload.get("mode") or "") != HARVEST_MODE:
        raise ValueError("continuity-rescue gate requires a current-tracker harvest report")
    if bool(payload.get("qualification_eligible", False)):
        raise ValueError("continuity-rescue harvest report cannot be qualification evidence")

    residuals = 0
    hard_negatives = 0
    verified_groups = 0
    verified_files = 0
    groups = payload.get("groups")
    if groups is None:
        groups = []
    if not isinstance(groups, list):
        raise ValueError("continuity-rescue harvest groups must be a list")

    for group in groups:
        if not isinstance(group, Mapping):
            raise ValueError("continuity-rescue harvest group must be an object")
        sessions = {str(item) for item in group.get("sessions") or () if item}
        frozen_media = group.get("frozen_media") or ()
        if not isinstance(frozen_media, list) or not frozen_media:
            raise ValueError("continuity-rescue harvest group is not frozen")
        frozen_sessions: set[str] = set()
        frozen_refs: list[continuity_harvest.SessionRef] = []
        for frozen in frozen_media:
            if not isinstance(frozen, Mapping):
                raise ValueError("continuity-rescue frozen media entry must be an object")
            session_name = str(frozen.get("session") or "").strip()
            session_path = _input_path(str(frozen.get("path") or ""))
            if not session_name or not session_path.is_dir():
                raise ValueError(f"continuity-rescue frozen session is missing: {session_path}")
            if session_path.name != session_name:
                raise ValueError("continuity-rescue frozen session path/name mismatch")
            frozen_sessions.add(session_name)
            group_root = session_path.parent.resolve()
            file_rows = frozen.get("files") or ()
            if not isinstance(file_rows, list) or not file_rows:
                raise ValueError("continuity-rescue frozen session has no bound files")
            for row in file_rows:
                if not isinstance(row, Mapping):
                    raise ValueError("continuity-rescue frozen file entry must be an object")
                relative = Path(str(row.get("path") or ""))
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("continuity-rescue frozen file path escapes its group")
                file_path = (group_root / relative).resolve()
                if not file_path.is_relative_to(group_root) or not file_path.is_file():
                    raise ValueError(f"continuity-rescue frozen file is missing: {file_path}")
                expected_bytes = int(row.get("bytes", -1))
                expected_sha = str(row.get("sha256") or "").lower()
                if file_path.stat().st_size != expected_bytes or sha256(file_path) != expected_sha:
                    raise ValueError(f"continuity-rescue frozen file hash mismatch: {file_path}")
                verified_files += 1
            frozen_ref = continuity_harvest._load_session(session_path)
            if frozen_ref is None:
                raise ValueError(f"continuity-rescue frozen session is unreadable: {session_path}")
            if (
                frozen_ref.engine_run_id != str(group.get("engine_run_id") or "")
                or frozen_ref.event_group_id != str(group.get("event_group_id") or "")
            ):
                raise ValueError("continuity-rescue frozen session lineage does not match report")
            frozen_refs.append(frozen_ref)
        if frozen_sessions != sessions:
            raise ValueError("continuity-rescue frozen sessions do not match the harvested group")

        # Promotion truth is recomputed from the frozen sidecars. The harvest
        # JSON is only an index plus byte/hash manifest; editing its event rows
        # cannot create evidence that is absent from the immutable copy.
        for event in continuity_harvest.analyze_group(frozen_refs):
            if str(event.get("truth_source") or "") != "independent_later_face":
                continue
            truth_class = str(event.get("truth_class") or "")
            cpu_outcome = str(event.get("cpu_appearance_outcome") or "")
            if truth_class == "same_person" and cpu_outcome in {"abstained", "wrong_link"}:
                residuals += 1
            elif truth_class == "different_person":
                hard_negatives += 1
        verified_groups += 1

    return {
        "path": _display_path(path),
        "sha256": sha256(path),
        "verified_frozen_groups": verified_groups,
        "verified_frozen_files": verified_files,
        "promotion_eligible_current_tracker_residuals": residuals,
        "hard_negatives": hard_negatives,
    }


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


def run_evidence(
    plan_path: Path,
    *,
    harvest_path: Path | None = None,
) -> Mapping[str, Any]:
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
    harvest = None if harvest_path is None else verify_frozen_harvest(harvest_path)
    residuals = promotion_eligible_residuals(plan.get("current_tracker_residuals") or ())
    negatives = list(plan.get("hard_negative_manifests") or ())
    residual_count = (
        len(residuals)
        if harvest is None
        else int(harvest["promotion_eligible_current_tracker_residuals"])
    )
    negative_count = len(negatives) if harvest is None else int(harvest["hard_negatives"])
    tracker_regressions_pass = bool(replays) and all(bool(row["passed"]) for row in replays)
    promotion_gate_ready = tracker_regressions_pass and residual_count > 0 and negative_count > 0

    next_required_evidence: list[str] = []
    if not tracker_regressions_pass:
        next_required_evidence.append(
            "Restore the current-tracker duplicate-spawn and two-person safety regressions before evaluating any learned challenger."
        )
    if residual_count == 0:
        next_required_evidence.append(
            "Freeze at least one face-confirmed residual produced by the current production tracker, including source/candidate crops before recorder retention removes them."
        )
    if negative_count == 0:
        next_required_evidence.append(
            "Freeze a geometry-plausible different-person hard negative from the same current tracker era."
        )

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
        "harvest_evidence": harvest,
        "historical_context": plan.get("historical_context") or {},
        "summary": {
            "tracker_regressions_pass": tracker_regressions_pass,
            "evidence_source": "plan_entries" if harvest is None else "frozen_harvest",
            "promotion_eligible_current_tracker_residuals": residual_count,
            "hard_negative_manifests": negative_count,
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
        "next_required_evidence": next_required_evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--harvest",
        type=Path,
        help="Optional frozen continuity harvest report to verify and use instead of manual plan entries.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_evidence(args.plan, harvest_path=args.harvest)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
