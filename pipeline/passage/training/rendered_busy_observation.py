"""Durable busy-world rendered-observation diagnostic for Passage.

This harness executes a source-bound synthetic physical world through Blender RGB,
production detector, TrackTrack, pose and (for complete worlds only) frozen
Passage. Synthetic actor identity is confined to physical truth/visibility
oracles and never enters RuntimeTape or Passage features.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.scene_crossing import EVENT_SUPPORT_MAX_DELAY_MS, SceneCrossingRuntime
from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.crowded_worlds import _dense_goal_world
from pipeline.passage.training.physical_worlds import articulated_body_points, project_body
from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.train import TruthEvent as ScoringTruthEvent, _score_settled_events
from pipeline.passage.training.worlds import Camera, actor_state, truth_for_crowded_world


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORLD_INDEX = 38
DEFAULT_WORLD_SEED = 13943182521238839284
DEFAULT_PATTERN = "dense_shuttle"
DEFAULT_SPLIT = "rendered-busy-qualified-dev"
DEFAULT_PHASE_SEED = DEFAULT_WORLD_SEED
DEFAULT_FPS = 15.0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360
PAIR_WINDOW_MS = 3_000.0
DEFAULT_PRE_ROLL_MS = 3_000.0
DEFAULT_POST_ROLL_MS = EVENT_SUPPORT_MAX_DELAY_MS
DEFAULT_ASSET = ROOT / ".codex/tools/mpfb-walk-loop-clothed-clean.glb"


def _camera_payload() -> dict[str, Camera]:
    return {
        role: Camera(
            slot_id=str(payload["slot_id"]),
            role=role,
            origin=tuple(float(value) for value in payload["origin"]),
            forward=tuple(float(value) for value in payload["forward"]),
            hfov_deg=float(payload["hfov_deg"]),
            hfov_source=str(payload["hfov_source"]),
        )
        for role, payload in rendered.active_camera_payload().items()
    }


def physical_visibility_contract(world: Any, truth: Any) -> dict[str, Any]:
    """Score only physical body visibility using the exact render camera payload."""
    actor = next(actor for actor in world.actors if actor.actor_id == truth.actor_id)
    cameras = _camera_payload()
    visible_by_role: dict[str, list[float]] = {role: [] for role in cameras}
    timestamp_ms = float(actor.start_ms)
    while timestamp_ms <= float(actor.end_ms) + 1e-6:
        state = actor_state(actor, timestamp_ms)
        if state is not None:
            position, heading = state
            points = articulated_body_points(
                position,
                height=actor.height,
                heading=heading,
                gait_phase=0.0,
            )
            for role, camera in cameras.items():
                if project_body(camera, points, world.scene) is not None:
                    visible_by_role[role].append(timestamp_ms)
        timestamp_ms += 50.0
    source_role, destination_role = (
        ("outside", "inside") if truth.direction == "entry" else ("inside", "outside")
    )
    source_before = [value for value in visible_by_role[source_role] if value <= truth.timestamp_ms]
    destination_after = [value for value in visible_by_role[destination_role] if value >= truth.timestamp_ms]
    source_last_ms = source_before[-1] if source_before else None
    destination_first_ms = destination_after[0] if destination_after else None
    qualified = bool(
        source_last_ms is not None
        and destination_first_ms is not None
        and float(truth.timestamp_ms) - source_last_ms <= PAIR_WINDOW_MS + 1e-6
        and destination_first_ms - float(truth.timestamp_ms) <= PAIR_WINDOW_MS + 1e-6
    )
    return {
        "qualified": qualified,
        "source_role": source_role,
        "destination_role": destination_role,
        "source_last_visible_ms": source_last_ms,
        "destination_first_visible_ms": destination_first_ms,
        "source_gap_ms": None if source_last_ms is None else float(truth.timestamp_ms) - source_last_ms,
        "destination_gap_ms": None if destination_first_ms is None else destination_first_ms - float(truth.timestamp_ms),
    }


def _compact_perception(perception: Mapping[str, Any]) -> dict[str, Any]:
    roles = {}
    for role, stats in (perception.get("roles") or {}).items():
        lifecycle = stats.get("tracker_lifecycle_timeline") or []
        detector = stats.get("raw_detector_timeline") or []
        roles[role] = {
            "detected_frames": len(stats.get("detected_frames") or []),
            "tracked_frames": len(stats.get("tracked_frames") or []),
            "pose_matched_frames": len(stats.get("pose_matched_frames") or []),
            "track_ids": list(stats.get("track_ids") or []),
            "max_active_tracks": max((len(row.get("active_track_ids") or []) for row in lifecycle), default=0),
            "max_known_tracks": max(
                (
                    len(set(row.get("active_track_ids") or ()) | set(row.get("lost_track_ids") or ()))
                    for row in lifecycle
                ),
                default=0,
            ),
            "max_detector_candidates": max(
                (len(row.get("candidates") or []) for row in detector), default=0
            ),
        }
    return {
        key: value
        for key, value in perception.items()
        if key not in {"roles"}
    } | {"roles": roles}


def _compact_perception_window(
    tape: Any,
    perception: Mapping[str, Any],
    *,
    start_ms: float,
    end_ms: float,
) -> dict[str, Any]:
    roles: dict[str, Any] = {}
    observations = [
        row
        for row in tape.observations
        if start_ms - 1e-9 <= float(row["timestamp_ms"]) <= end_ms + 1e-9
    ]
    for role, stats in (perception.get("roles") or {}).items():
        detector = [
            row
            for row in (stats.get("raw_detector_timeline") or ())
            if start_ms - 1e-9 <= float(row["timestamp_ms"]) <= end_ms + 1e-9
        ]
        lifecycle = [
            row
            for row in (stats.get("tracker_lifecycle_timeline") or ())
            if start_ms - 1e-9 <= float(row["timestamp_ms"]) <= end_ms + 1e-9
        ]
        role_observations = [row for row in observations if str(row["camera_role"]) == role]
        tracked_frames = {int(row["frame_index"]) for row in role_observations}
        pose_frames = {
            int(row["frame_index"])
            for row in role_observations
            if any(float(point[2]) > 0.0 for point in (row.get("pose_keypoints") or ()))
        }
        roles[role] = {
            "detected_frames": sum(bool(row.get("candidates")) for row in detector),
            "tracked_frames": len(tracked_frames),
            "pose_matched_frames": len(pose_frames),
            "track_ids": sorted({int(row["local_track_id"]) for row in role_observations}),
            "max_active_tracks": max(
                (len(row.get("active_track_ids") or ()) for row in lifecycle), default=0
            ),
            "max_known_tracks": max(
                (
                    len(set(row.get("active_track_ids") or ()) | set(row.get("lost_track_ids") or ()))
                    for row in lifecycle
                ),
                default=0,
            ),
            "max_detector_candidates": max(
                (len(row.get("candidates") or ()) for row in detector), default=0
            ),
        }
    return {
        "local_start_ms": float(start_ms),
        "local_end_ms": float(end_ms),
        "observation_count": len(observations),
        "boundary_count": sum(
            start_ms - 1e-9 <= float(row.timestamp_ms) <= end_ms + 1e-9
            for row in tape.boundaries
        ),
        "roles": roles,
    }


def _world(args: argparse.Namespace) -> Any:
    world = _dense_goal_world(
        int(args.world_index),
        pattern=str(args.pattern),
        seed=int(args.world_seed),
        split=str(args.split),
    )
    if world.seed != int(args.world_seed):
        raise RuntimeError("busy world seed changed")
    if world.pattern != str(args.pattern):
        raise RuntimeError("busy world pattern changed")
    return world


def _build_spec(args: argparse.Namespace, world: Any, output_dir: Path) -> dict[str, Any]:
    full = rendered.build_owned_world_render_spec(
        output_dir=output_dir,
        actors=world.actors,
        fps=float(args.fps),
        width=int(args.width),
        height=int(args.height),
        clip=str(args.clip),
        animation_phase_seed=int(args.phase_seed),
        animation_glb=Path(args.animation_glb),
    )
    if args.window_start_ms is None:
        return full
    analysis_start_ms = float(args.window_start_ms)
    analysis_end_ms = float(args.window_end_ms)
    score_window = bool(getattr(args, "score_window", False))
    requested_pre_roll_ms = max(0.0, float(getattr(args, "pre_roll_ms", DEFAULT_PRE_ROLL_MS)))
    requested_post_roll_ms = max(0.0, float(getattr(args, "post_roll_ms", 0.0)))
    # Exact raw-RGB Passage scoring cannot use a finite arbitrary pre-roll:
    # TrackTrack's active state is recursive and has no bounded forgetting
    # contract.  Scored windows therefore replay from the owned world origin
    # and save work only by truncating the suffix after settlement completes.
    pre_roll_ms = analysis_start_ms if score_window else requested_pre_roll_ms
    post_roll_ms = (
        max(requested_post_roll_ms, DEFAULT_POST_ROLL_MS)
        if score_window
        else requested_post_roll_ms
    )
    render_start_ms = 0.0 if score_window else max(0.0, analysis_start_ms - pre_roll_ms)
    render_end_ms = analysis_end_ms + post_roll_ms
    sliced = rendered.slice_owned_world_render_spec(
        full,
        output_dir=output_dir,
        world_start_ms=render_start_ms,
        world_end_ms=render_end_ms,
        width=int(args.width),
        height=int(args.height),
    )
    window = sliced["diagnostic_window"]
    window["analysis_world_start_ms"] = analysis_start_ms
    window["analysis_world_end_ms"] = analysis_end_ms
    window["requested_pre_roll_ms"] = requested_pre_roll_ms
    window["requested_post_roll_ms"] = requested_post_roll_ms
    window["effective_pre_roll_ms"] = analysis_start_ms - float(window["world_clock_start_ms"])
    window["effective_post_roll_ms"] = float(window["world_clock_end_ms"]) - analysis_end_ms
    window["settlement_tail_required_ms"] = float(DEFAULT_POST_ROLL_MS)
    window["passage_scoring_eligible"] = score_window
    if score_window:
        window["causal_history_mode"] = "exact_owned_world_prefix_from_zero"
    return sliced


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output).resolve()
    sources_before = source_bindings()
    if output_dir.exists() and not args.reuse_render:
        if not args.overwrite:
            raise FileExistsError(f"output exists; use --overwrite or --reuse-render: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    production, detector, pose, passage_model, tracker = rendered._model_paths()

    world = _world(args)
    owner_truth = tuple(truth_for_crowded_world(world))
    visibility = {
        f"{row.actor_id}:{row.occurrence}:{row.direction}": physical_visibility_contract(world, row)
        for row in owner_truth
    }
    if args.require_all_visible and (
        not owner_truth or not all(row["qualified"] for row in visibility.values())
    ):
        raise RuntimeError("busy world fails the exact-camera 3 s physical visibility contract")

    requested_spec = _build_spec(args, world, output_dir)
    spec_path = output_dir / "render-spec.json"
    manifest_path = output_dir / "render-manifest.json"
    blender_metrics = None
    if args.reuse_render:
        if not spec_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("--reuse-render requires render-spec.json and render-manifest.json")
        existing = json.loads(spec_path.read_text(encoding="utf-8"))
        rendered._validate_reused_spec(existing, requested_spec)
        spec = existing
        process_path = output_dir / "blender-process.json"
        if process_path.is_file():
            blender_metrics = json.loads(process_path.read_text(encoding="utf-8"))
    else:
        blender = rendered.discover_blender(args.blender)
        spec = {
            **requested_spec,
            "renderer": {
                "blender_version": rendered._blender_version(blender),
                "worker_sha256": sha256_file(rendered.BLENDER_WORKER),
            },
        }
        spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.prepare_only:
            return {
                "prepared": str(spec_path),
                "spec_sha256": sha256_file(spec_path),
                "world_seed": world.seed,
                "actor_count": len(world.actors),
                "truth_event_count": len(owner_truth),
                "visibility": visibility,
            }
        blender_metrics = rendered._run_blender(blender, spec_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("spec_sha256") != sha256_file(spec_path):
        raise RuntimeError("busy render manifest is not bound to the current specification")
    if int(manifest.get("actor_count", -1)) != len(world.actors):
        raise RuntimeError("busy render actor count changed")

    perception_started = time.perf_counter()
    tape, perception = rendered._production_tape(
        output_dir=output_dir,
        manifest=manifest,
        production=production,
    )
    perception_wall_seconds = time.perf_counter() - perception_started
    rendered._write_tape(output_dir / "runtime-tape.json", tape)
    detail_path = output_dir / "perception-detail.json"
    detail_path.write_text(json.dumps(perception, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    window = spec.get("diagnostic_window")
    analysis_perception = None
    if window is not None:
        render_world_start_ms = float(window["world_clock_start_ms"])
        analysis_perception = _compact_perception_window(
            tape,
            perception,
            start_ms=float(window["analysis_world_start_ms"]) - render_world_start_ms,
            end_ms=float(window["analysis_world_end_ms"]) - render_world_start_ms,
        )
    passage = None
    score_window = bool(getattr(args, "score_window", False))
    if not args.perception_only and (window is None or score_window):
        truth_rows = owner_truth
        truth_shift_ms = 0.0
        analysis_local_start_ms = None
        analysis_local_end_ms = None
        if window is not None:
            render_world_start_ms = float(window["world_clock_start_ms"])
            analysis_world_start_ms = float(window["analysis_world_start_ms"])
            analysis_world_end_ms = float(window["analysis_world_end_ms"])
            truth_rows = tuple(
                row
                for row in owner_truth
                if analysis_world_start_ms - 1e-9
                <= float(row.timestamp_ms)
                <= analysis_world_end_ms + 1e-9
            )
            truth_shift_ms = render_world_start_ms
            analysis_local_start_ms = analysis_world_start_ms - render_world_start_ms
            analysis_local_end_ms = analysis_world_end_ms - render_world_start_ms
        truth = tuple(
            ScoringTruthEvent(
                world_id=row.world_id,
                family=world.pattern,
                actor_id=row.actor_id,
                direction=row.direction,
                timestamp_ms=float(row.timestamp_ms) - truth_shift_ms,
            )
            for row in truth_rows
        )
        runtime = SceneCrossingRuntime(checkpoint_path=passage_model, run_id=world.world_id)
        passage_started = time.perf_counter()
        snapshot = replay_runtime_tape(runtime, tape)
        passage_seconds = time.perf_counter() - passage_started
        public_events = list(snapshot.get("events") or ())
        scoring_events = public_events
        if analysis_local_start_ms is not None and analysis_local_end_ms is not None:
            scoring_events = [
                event
                for event in public_events
                if analysis_local_start_ms - 1e-9
                <= float(event["timestamp_ms"])
                <= analysis_local_end_ms + 1e-9
            ]
        scoring_snapshot = {**snapshot, "events": scoring_events}
        events = settled_events_from_snapshot(scoring_snapshot, stream_id=world.world_id)
        metrics = _score_settled_events(
            events,
            truth_events=truth,
            observable_event_keys=frozenset(),
            family_by_stream={world.world_id: world.pattern},
        )
        passage = {
            "seconds": passage_seconds,
            "model_sha256": sha256_file(passage_model),
            "events": scoring_events,
            "all_events": public_events if window is not None else scoring_events,
            "metrics": metrics,
            "truth_timestamp_shift_ms": truth_shift_ms,
            "analysis_local_start_ms": analysis_local_start_ms,
            "analysis_local_end_ms": analysis_local_end_ms,
            "support_decisions": list(snapshot.get("recent_support_decisions") or ()),
            "support_edges": list(snapshot.get("recent_support_edges") or ()),
        }

    require_stable_source_binding(sources_before)
    report = {
        "schema_version": 1,
        "synthetic_only": True,
        "purpose": (
            "busy-world full rendered observation diagnostic"
            if window is None
            else (
                "busy-world bounded-causal rendered Passage diagnostic"
                if score_window
                else "busy-world rendered observer-fidelity window; Passage scoring intentionally disabled"
            )
        ),
        "world": {
            "world_id": world.world_id,
            "world_seed": world.seed,
            "pattern": world.pattern,
            "actor_count": len(world.actors),
            "truth": [asdict(row) for row in owner_truth],
            "physical_visibility": visibility,
        },
        "render": {
            "width": int(spec["width"]),
            "height": int(spec["height"]),
            "fps": float(manifest["fps"]),
            "duration_seconds": float(manifest["duration_seconds"]),
            "source_frames": int(manifest["source_frames"]),
            "render_seconds": float(manifest["render_seconds"]),
            "total_seconds": float(manifest["total_seconds"]),
            "first_frame_pair_seconds": manifest.get("first_frame_pair_seconds"),
            "steady_frame_pair_seconds_p50": manifest.get("steady_frame_pair_seconds_p50"),
            "steady_frame_pair_seconds_p95": manifest.get("steady_frame_pair_seconds_p95"),
            "steady_frame_pair_seconds_max": manifest.get("steady_frame_pair_seconds_max"),
            "spec_sha256": sha256_file(spec_path),
            "manifest_sha256": sha256_file(manifest_path),
            "frame_set_sha256": rendered.rendered_frame_set_sha256(output_dir, manifest),
            "process": blender_metrics,
            "diagnostic_window": window,
        },
        "perception": _compact_perception(perception),
        "analysis_perception": analysis_perception,
        "perception_wall_seconds": perception_wall_seconds,
        "passage": passage,
        "artifacts": {
            "animation_sha256": sha256_file(Path(args.animation_glb)),
            "detector_sha256": sha256_file(detector),
            "pose_sha256": sha256_file(pose),
            "tracker_sha256": sha256_file(tracker),
            "runtime_tape_sha256": sha256_file(output_dir / "runtime-tape.json"),
            "perception_detail_sha256": sha256_file(detail_path),
        },
        "source_binding": {
            "files": len(sources_before),
            "sha256": rendered._binding_digest(sources_before),
        },
        "limitations": [
            "Synthetic diagnostic only; reviewed real recordings remain evaluation/veto only.",
            "Actor identity is used only for physical truth/visibility diagnostics and never enters RuntimeTape or Passage.",
            "Camera intrinsics, room photometry, furniture and body/appearance diversity remain approximate.",
        ],
    }
    if window is not None and not score_window:
        report["limitations"].append(
            "This truncated world window carries tracker pre-roll but not the full P065 causal warmup; use it only for detector/tracker/pose observer-fidelity comparison."
        )
    elif window is not None:
        report["limitations"].append(
            "The bounded-causal score is synthetic diagnostic evidence only. Its warmup is derived from the installed Passage checkpoint receptive field, retained-track lifetime and motion-history reach plus the configured tracker buffer; its tail covers the support deadline. It is not model-selection evidence."
        )
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-index", type=int, default=DEFAULT_WORLD_INDEX)
    parser.add_argument("--world-seed", type=int, default=DEFAULT_WORLD_SEED)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--phase-seed", type=int, default=DEFAULT_PHASE_SEED)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--clip", default="Animation")
    parser.add_argument("--animation-glb", type=Path, default=DEFAULT_ASSET)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--window-start-ms", type=float)
    parser.add_argument("--window-end-ms", type=float)
    parser.add_argument(
        "--pre-roll-ms",
        type=float,
        default=DEFAULT_PRE_ROLL_MS,
        help="observer warmup before --window-start-ms; ignored by --score-window, which replays from world time 0",
    )
    parser.add_argument(
        "--post-roll-ms",
        type=float,
        default=0.0,
        help="observer tail after --window-end-ms; --score-window automatically raises this to the support deadline",
    )
    parser.add_argument(
        "--score-window",
        action="store_true",
        help="score only the requested world-time window after enforcing causal warmup and settlement tail",
    )
    parser.add_argument("--require-all-visible", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--perception-only", action="store_true")
    parser.add_argument("--reuse-render", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if (args.window_start_ms is None) != (args.window_end_ms is None):
        parser.error("--window-start-ms and --window-end-ms must be provided together")
    if args.reuse_render and args.prepare_only:
        parser.error("--reuse-render and --prepare-only cannot be combined")
    if args.score_window and args.window_start_ms is None:
        parser.error("--score-window requires --window-start-ms and --window-end-ms")
    if args.score_window and args.perception_only:
        parser.error("--score-window and --perception-only cannot be combined")
    result = run(args)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
