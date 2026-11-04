"""Synthetic-only stage diagnostic for body-clear tangential observation fidelity.

For one previously selected body-clear route, compare source-box narrowing at
four stages on the same fresh phased worlds: ideal raw detections, stressed raw
detections, ideal detections after production tracking, and stressed detections
after production tracking. Passage is never scored.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.experiment.tangential_body_clear_route_search_phase_aligned.run import (
    ACTOR_START_MS,
    HEIGHT_M,
    SOURCE_PRE_ROLL_MS,
    SPEED_M_S,
    TAIL_WAIT_MS,
    _route_points,
    _timed_route,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.physical_worlds import synthetic_observation_stress
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.synthetic import (
    SyntheticVisibilityProfile,
    camera_domain_variants,
    generate_passage_detection_stream,
    passage_detection_frame_count,
    runtime_track_replay,
)
from pipeline.passage.training.timing import DEFAULT_CAMERA_TIMING_PROFILE, DEFAULT_TEMPORAL_PHASE_PROFILE, apply_temporal_phase, camera_pair_source_skew_ms
from pipeline.passage.training.train import DEFAULT_TRACKER, _tracker_args, _truth_events
from pipeline.passage.training.worlds import Actor, CrowdedWorld, Scene

ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-observer-stage-diagnostic-20261104.json"
SEED = 2026115290
RADIUS_M = 1.30
END_BEARING_DEG = -45.0
SOURCE_FPS = (15.0, 20.0, 30.0)
REPLICATES = 2
OFFSETS_MS = (-1500.0, -1000.0, -500.0, 0.0)
NEAREST_TOLERANCE_MS = 300.0


def _seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _item(replicate: int, fps: float) -> CurriculumWorld:
    points = _route_points(RADIUS_M, END_BEARING_DEG)
    route = _timed_route(points)
    duration_ms = SOURCE_PRE_ROLL_MS + sum(
        math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:])
    ) + TAIL_WAIT_MS
    actor = Actor(
        actor_id="observer-stage-subject",
        scenario="goal_walk",
        x=float(points[0][0]),
        height=HEIGHT_M,
        start_ms=ACTOR_START_MS,
        end_ms=ACTOR_START_MS + duration_ms,
        floor_trajectory=route,
    )
    world = CrowdedWorld(
        world_id=f"tangential-observer-stage-r{replicate}-fps{int(fps)}",
        split="tangential-observer-stage-diagnostic",
        seed=_seed(SEED, replicate, fps),
        pattern="tangential_edge_exit",
        actors=(actor,),
        scene=Scene(),
    )
    return CurriculumWorld(
        family="tangential_edge_transfer",
        world=world,
        observation_options={"fps": float(fps), "camera": {"randomize_geometry": 0.0}},
    )


def _nearest_width(rows: Sequence[tuple[float, float]], target_ms: float) -> float | None:
    if not rows:
        return None
    timestamp, width = min(rows, key=lambda row: abs(row[0] - target_ms))
    return None if abs(timestamp - target_ms) > NEAREST_TOLERANCE_MS else float(width)


def _raw_rows(stream: Mapping[str, Any], *, actor_id: str, frame_width: float) -> list[tuple[float, float]]:
    output = []
    for frame in stream["frames"]:
        payload = frame["inside"]
        timestamp = float(payload["source_timestamp_ms"])
        actors = list(payload["actors"])
        for index, actor in enumerate(actors):
            if str(actor) != actor_id:
                continue
            row = payload["rows"][index]
            output.append((timestamp, max(0.0, float(row[2]) - float(row[0])) / frame_width))
    return output


def _tracked_rows(tape: Any, labels: Sequence[Mapping[str, Any]], *, actor_id: str) -> list[tuple[float, float]]:
    output = []
    for observation, label in zip(tape.observations, labels, strict=True):
        if str(label.get("camera_role")) != "inside" or str(label.get("actor_id")) != actor_id:
            continue
        width = max(0.0, float(observation["bbox"][2]) - float(observation["bbox"][0])) / max(1.0, float(observation["frame_size"][0]))
        output.append((float(observation["timestamp_ms"]), width))
    return output


def _profile(rows: Sequence[tuple[float, float]], truth_ms: float) -> dict[str, Any]:
    values = {str(int(offset)): _nearest_width(rows, truth_ms + offset) for offset in OFFSETS_MS}
    baseline = values["-1500"]
    normalized = {
        key: (None if value is None or baseline is None or baseline <= 1e-12 else float(value) / float(baseline))
        for key, value in values.items()
    }
    before = normalized["-500"]
    center = normalized["0"]
    checks = {
        "baseline_supported": baseline is not None,
        "minus500_supported": before is not None,
        "center_supported": center is not None,
        "narrow_by_minus500": before is not None and float(before) < 1.0,
        "narrows_further_by_center": center is not None and before is not None and float(center) < float(before),
    }
    return {"widths": values, "normalized": normalized, "checks": checks, "pass": all(checks.values())}


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    rows = []
    tracker_args = _tracker_args(DEFAULT_TRACKER)
    with exclusive_heavy_job(ROOT, action="tangential-observer-stage-diagnostic"):
        for replicate in range(REPLICATES):
            for fps in SOURCE_FPS:
                item = _item(replicate, fps)
                truth = _truth_events(item)
                if len(truth) != 1 or truth[0].direction != "exit":
                    raise RuntimeError("observer-stage world lost exact exit truth")
                prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
                world = prepared.world
                cameras = recording_constrained_cameras(scene=world.scene)
                cameras = camera_domain_variants(cameras, {"randomize_geometry": 0.0}, world_seed=world.seed, scene=world.scene)
                frame_count = passage_detection_frame_count(world, fps=fps)
                pair_skew = camera_pair_source_skew_ms(
                    world_seed=world.seed,
                    frame_count=frame_count,
                    fps=fps,
                    profile_name=DEFAULT_CAMERA_TIMING_PROFILE,
                )
                common = dict(
                    world=world,
                    cameras=cameras,
                    scene=world.scene,
                    fps=fps,
                    pair_source_skew_ms=pair_skew,
                    visibility_profile=SyntheticVisibilityProfile(),
                )
                ideal_stream = generate_passage_detection_stream(stress_profile=None, **common)
                stressed_stream = generate_passage_detection_stream(stress_profile=synthetic_observation_stress(world.seed), **common)
                ideal_tape, ideal_labels = runtime_track_replay(
                    world,
                    ideal_stream,
                    cameras=cameras,
                    tracker_args=tracker_args,
                    scene=world.scene,
                    retire_tracks=False,
                    include_pose=False,
                )
                stressed_tape, stressed_labels = runtime_track_replay(
                    world,
                    stressed_stream,
                    cameras=cameras,
                    tracker_args=tracker_args,
                    scene=world.scene,
                    retire_tracks=False,
                    include_pose=False,
                )
                actor_id = world.actors[0].actor_id
                truth_ms = float(truth[0].timestamp_ms)
                rows.append({
                    "replicate": replicate,
                    "fps": fps,
                    "truth_timestamp_ms": truth_ms,
                    "ideal_raw": _profile(_raw_rows(ideal_stream, actor_id=actor_id, frame_width=float(cameras["inside"].width)), truth_ms),
                    "stressed_raw": _profile(_raw_rows(stressed_stream, actor_id=actor_id, frame_width=float(cameras["inside"].width)), truth_ms),
                    "ideal_tracked": _profile(_tracked_rows(ideal_tape, ideal_labels, actor_id=actor_id), truth_ms),
                    "stressed_tracked": _profile(_tracked_rows(stressed_tape, stressed_labels, actor_id=actor_id), truth_ms),
                })
    stages = ("ideal_raw", "stressed_raw", "ideal_tracked", "stressed_tracked")
    summary = {
        stage: {
            "passes": sum(int(row[stage]["pass"]) for row in rows),
            "profiles": len(rows),
            "by_fps": {
                str(int(fps)): sum(int(row[stage]["pass"]) for row in rows if float(row["fps"]) == fps)
                for fps in SOURCE_FPS
            },
        }
        for stage in stages
    }
    result = {
        "schema_version": 1,
        "kind": "passage_tangential_observer_stage_diagnostic",
        "date": "2026-11-04",
        "decision": "diagnosis_only_no_model_selection",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "geometry": {"radius_m": RADIUS_M, "end_bearing_deg": END_BEARING_DEG},
        "source_fps": SOURCE_FPS,
        "replicates": REPLICATES,
        "summary": summary,
        "rows": rows,
        "bindings": {"helper_sha256": sha256_file(Path(__file__))},
        "policy": "Stage-local synthetic diagnosis only. Same phased world and fixed camera feed ideal/stressed detector streams and production tracking. Passage and reviewed-real data are not read.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(json.dumps({"result": str(RESULT), "summary": result["summary"]}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
