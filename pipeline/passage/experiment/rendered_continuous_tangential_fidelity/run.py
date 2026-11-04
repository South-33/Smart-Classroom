"""Test generator-owned continuous tangential RGB source approaches.

The historical isolated RGB edge route depended on a stationary source hold to
seed TrackTrack. This experiment instead starts from the existing matched
tangential exit/turnback generator and extends only its first moving segment at
the generator-owned walking speed. The extension guarantees moving source
history before the -1.5 s fidelity sample. No detector or Passage score selects
the route. Passage is not instantiated or scored.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2

from pipeline.passage.training import rendered_observation as ro
from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.physical_worlds import Camera, Scene, articulated_body_points, project_body
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import require_stable_source_binding, sha256_file, source_bindings
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    _TANGENTIAL_BODY_CLEARANCE_M,
    actor_state,
    generate_tangential_edge_transfer_worlds,
    truth_for_crowded_world,
)
from pipeline.runtime.config import load_production_config


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/rendered-continuous-tangential-fidelity-v4-freeze-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/rendered-continuous-tangential-fidelity-v4-smoke-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/rendered-continuous-tangential-fidelity-v4-20261104.json"
OUTPUT_ROOT = ROOT / "pipeline/passage/training/output/rendered-observation"
ASSET = ROOT / "pipeline/passage/training/assets/human-motion/locomotion.glb"
HELD_ROUTE_DIAGNOSIS = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-requalification-v1-diagnosis-20261104.json"

FPS = 15.0
TECHNICAL_SIZE = (640, 360)
SCIENTIFIC_SIZE = (1920, 1080)
CLIP = "Walk_Loop"
TECHNICAL_ROUTE_SEED = 2026119304
SCIENTIFIC_ROUTE_SEEDS = (2026119311, 2026119341, 2026119351)
TECHNICAL_SPLIT = "rendered-continuous-tangential-smoke"
SCIENTIFIC_SPLIT = "rendered-continuous-tangential-scientific"
TARGET_CROSSING_MS = 3000.0
BASELINE_BEFORE_CROSSING_MS = 1500.0
MID_BEFORE_CROSSING_MS = 500.0
PROFILE_TOLERANCE_MS = 150.0
TRACK_IOU_MIN = 0.50
RAW_IOU_MIN = 0.30
DESTINATION_WINDOW_MS = 1500.0
MIN_IDEAL_PREBASELINE_FRAMES = 3
MIN_MECHANISM_PAIRS = 2

GATE = {
    "pair_count": len(SCIENTIFIC_ROUTE_SEEDS),
    "minimum_mechanism_pairs": MIN_MECHANISM_PAIRS,
    "all_physical_pairs_required": True,
    "all_prebranch_pixels_exact_required": True,
}


def _route_points(actor: Actor) -> tuple[tuple[float, float], ...]:
    return tuple((float(row[1]), float(row[2])) for row in actor.floor_trajectory)


def _extend_actor(actor: Actor, *, lead_ms: float) -> tuple[Actor, dict[str, float]]:
    if actor.floor_headings:
        raise RuntimeError("continuous tangential generator unexpectedly carries explicit headings")
    duration_ms = float(actor.end_ms) - float(actor.start_ms)
    rows = tuple(actor.floor_trajectory)
    if duration_ms <= 0.0 or len(rows) < 2:
        raise RuntimeError("continuous tangential actor has invalid route duration")
    first = (float(rows[0][1]), float(rows[0][2]))
    second = (float(rows[1][1]), float(rows[1][2]))
    segment_m = math.dist(first, second)
    segment_ms = (float(rows[1][0]) - float(rows[0][0])) * duration_ms
    if segment_m <= 1e-9 or segment_ms <= 1e-9:
        raise RuntimeError("continuous tangential actor has degenerate initial movement")
    speed_m_s = segment_m / (segment_ms / 1000.0)
    lead_distance_m = speed_m_s * float(lead_ms) / 1000.0
    reverse_x = (first[0] - second[0]) / segment_m
    reverse_y = (first[1] - second[1]) / segment_m
    start = (
        first[0] + reverse_x * lead_distance_m,
        first[1] + reverse_y * lead_distance_m,
    )
    new_duration_ms = duration_ms + float(lead_ms)
    trajectory = [(0.0, *start)]
    trajectory.extend(
        (
            (float(lead_ms) + float(row[0]) * duration_ms) / new_duration_ms,
            float(row[1]),
            float(row[2]),
        )
        for row in rows
    )
    return (
        replace(
            actor,
            actor_id="primary-edge",
            x=float(start[0]),
            start_ms=0.0,
            end_ms=new_duration_ms,
            floor_trajectory=tuple(trajectory),
        ),
        {
            "native_initial_speed_m_s": speed_m_s,
            "lead_duration_ms": float(lead_ms),
            "lead_distance_m": lead_distance_m,
            "start_x_m": float(start[0]),
            "start_y_m": float(start[1]),
        },
    )


def _pair(*, route_seed: int, split: str) -> tuple[Actor, Actor, dict[str, Any]]:
    worlds = generate_tangential_edge_transfer_worlds(2, split=split, base_seed=route_seed)
    if len(worlds) != 2:
        raise RuntimeError("continuous tangential generator did not return one matched pair")
    positive_world, control_world = worlds
    if positive_world.pattern != "tangential_edge_exit" or control_world.pattern != "tangential_edge_turnback":
        raise RuntimeError("continuous tangential pair branch order changed")
    positive_raw, control_raw = positive_world.actors[0], control_world.actors[0]
    raw_truth = tuple(truth_for_crowded_world(positive_world))
    if len(raw_truth) != 1 or raw_truth[0].direction != "exit":
        raise RuntimeError("continuous tangential positive truth changed")
    original_crossing_ms = float(raw_truth[0].timestamp_ms) - float(positive_raw.start_ms)
    lead_ms = TARGET_CROSSING_MS - original_crossing_ms
    if lead_ms <= 0.0:
        raise RuntimeError("continuous tangential route already crosses after target clock")
    positive, lead_meta = _extend_actor(positive_raw, lead_ms=lead_ms)
    control, control_meta = _extend_actor(control_raw, lead_ms=lead_ms)
    if any(abs(float(lead_meta[key]) - float(control_meta[key])) > 1e-9 for key in lead_meta):
        raise RuntimeError("continuous tangential matched lead-in diverged")
    pos_rows, ctl_rows = tuple(positive.floor_trajectory), tuple(control.floor_trajectory)
    shared = 0
    for left, right in zip(pos_rows, ctl_rows):
        if any(abs(float(a) - float(b)) > 1e-9 for a, b in zip(left, right)):
            break
        shared += 1
    if shared < 4 or shared >= min(len(pos_rows), len(ctl_rows)):
        raise RuntimeError("continuous tangential matched prefix changed")
    branch_ms = float(pos_rows[shared - 1][0]) * float(positive.end_ms)
    positive_truth = tuple(
        truth_for_crowded_world(CrowdedWorld("continuous-positive", split, route_seed, "exit", (positive,), Scene()))
    )
    control_truth = tuple(
        truth_for_crowded_world(CrowdedWorld("continuous-control", split, route_seed, "turnback", (control,), Scene()))
    )
    if len(positive_truth) != 1 or abs(float(positive_truth[0].timestamp_ms) - TARGET_CROSSING_MS) > 1e-6:
        raise RuntimeError("continuous tangential crossing clock changed")
    if control_truth:
        raise RuntimeError("continuous tangential control acquired crossing truth")
    return positive, control, {
        "route_seed": int(route_seed),
        "split": split,
        "original_positive_world_id": positive_world.world_id,
        "original_control_world_id": control_world.world_id,
        "original_crossing_ms": original_crossing_ms,
        "crossing_ms": float(positive_truth[0].timestamp_ms),
        "branch_ms": branch_ms,
        "baseline_ms": TARGET_CROSSING_MS - BASELINE_BEFORE_CROSSING_MS,
        "mid_ms": TARGET_CROSSING_MS - MID_BEFORE_CROSSING_MS,
        "height_m": float(positive.height),
        **lead_meta,
        "positive_points": [list(row) for row in _route_points(positive)],
        "control_points": [list(row) for row in _route_points(control)],
    }


def _path_clear(points: Sequence[tuple[float, float]]) -> bool:
    scene = Scene()
    return all(
        _wall_clear(left, right, _TANGENTIAL_BODY_CLEARANCE_M, scene)
        for left, right in zip(points, points[1:])
    )


def _physical_summary(*, route_seed: int, split: str) -> dict[str, Any]:
    positive, control, metadata = _pair(route_seed=route_seed, split=split)
    positive_trajectory = ro.sampled_actor_trajectory(
        positive,
        fps=FPS,
        post_actor_tail_ms=0.0,
    )
    control_trajectory = ro.sampled_actor_trajectory(
        control,
        fps=FPS,
        post_actor_tail_ms=0.0,
    )
    prefix_last_frame = int(math.floor(float(metadata["branch_ms"]) * FPS / 1000.0 + 1e-9))
    camera = _camera("inside", width=SCIENTIFIC_SIZE[0], height=SCIENTIFIC_SIZE[1])
    ideal_prebaseline_frames = 0
    frame = 0
    while frame / FPS * 1000.0 <= float(metadata["baseline_ms"]) + 1e-9:
        timestamp_ms = frame / FPS * 1000.0
        state = actor_state(positive, timestamp_ms)
        if state is not None:
            position, heading = state
            body = articulated_body_points(position, height=positive.height, heading=heading, gait_phase=0.0)
            if project_body(camera, body, Scene()) is not None:
                ideal_prebaseline_frames += 1
        frame += 1
    checks = {
        "positive_path_clear": _path_clear(_route_points(positive)),
        "control_path_clear": _path_clear(_route_points(control)),
        "equal_actor_duration": abs(float(positive.end_ms) - float(control.end_ms)) <= 1e-9,
        "continuous_from_frame_zero": len(positive_trajectory["samples"]) > 1 and float(positive_trajectory["samples"][1]["path_distance_m"]) > 0.0,
        "crossing_clock": abs(float(metadata["crossing_ms"]) - TARGET_CROSSING_MS) <= 1e-6,
        "baseline_after_motion_start": float(metadata["baseline_ms"]) > 0.0,
        "baseline_before_branch": float(metadata["baseline_ms"]) <= float(metadata["branch_ms"]) + 1e-6,
        "ideal_prebaseline_support": ideal_prebaseline_frames >= MIN_IDEAL_PREBASELINE_FRAMES,
        "shared_prefix_headings": [
            row["heading_xy"]
            for row in positive_trajectory["samples"][: prefix_last_frame + 1]
        ]
        == [
            row["heading_xy"]
            for row in control_trajectory["samples"][: prefix_last_frame + 1]
        ],
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "route": metadata,
        "branch_ms": float(metadata["branch_ms"]),
        "positive_duration_ms": float(positive.end_ms),
        "control_duration_ms": float(control.end_ms),
        "ideal_prebaseline_support_frames": ideal_prebaseline_frames,
    }


def _camera(role: str, *, width: int, height: int) -> Camera:
    payload = ro.active_camera_payload()[role]
    return Camera(
        slot_id=str(payload["slot_id"]),
        role=role,  # type: ignore[arg-type]
        origin=tuple(float(value) for value in payload["origin"]),
        forward=tuple(float(value) for value in payload["forward"]),
        hfov_deg=float(payload["hfov_deg"]),
        hfov_source=str(payload["hfov_source"]),
        width=int(width),
        height=int(height),
    )


def _projected_bbox(spec: Mapping[str, Any], *, frame_index: int, role: str) -> tuple[float, float, float, float] | None:
    samples = spec["trajectory"]["samples"]
    if not 0 <= frame_index < len(samples):
        return None
    sample = samples[frame_index]
    if not bool(sample.get("actor_present", True)):
        return None
    body = articulated_body_points(
        sample["position_m"],
        height=float(spec["actor_height_m"]),
        heading=sample["heading_xy"],
        gait_phase=0.0,
    )
    projected = project_body(
        _camera(role, width=int(spec["width"]), height=int(spec["height"])),
        body,
        Scene(),
    )
    return None if projected is None else projected.bbox


def _bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx1, ly1, lx2, ly2 = (float(value) for value in left)
    rx1, ry1, rx2, ry2 = (float(value) for value in right)
    ix = max(0.0, min(lx2, rx2) - max(lx1, rx1))
    iy = max(0.0, min(ly2, ry2) - max(ly1, ry1))
    intersection = ix * iy
    union = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1) + max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1) - intersection
    return intersection / union if union > 1e-9 else 0.0


def _target_rows(tape: Any, spec: Mapping[str, Any], *, role: str) -> list[dict[str, Any]]:
    rows = []
    for row in tape.observations:
        if str(row["camera_role"]) != role:
            continue
        frame_index = int(row["frame_index"])
        target = _projected_bbox(spec, frame_index=frame_index, role=role)
        if target is None or _bbox_iou(row["bbox"], target) < TRACK_IOU_MIN:
            continue
        x1, _y1, x2, _y2 = (float(value) for value in row["bbox"])
        rows.append(
            {
                "frame_index": frame_index,
                "timestamp_ms": float(row["timestamp_ms"]),
                "track_id": int(row["local_track_id"]),
                "confidence": float(row["detection_confidence"]),
                "width_fraction": max(0.0, x2 - x1) / float(row["frame_size"][0]),
                "bbox": [float(value) for value in row["bbox"]],
            }
        )
    return sorted(rows, key=lambda row: float(row["timestamp_ms"]))


def _nearest(rows: Sequence[Mapping[str, Any]], target_ms: float) -> Mapping[str, Any] | None:
    if not rows:
        return None
    row = min(rows, key=lambda value: abs(float(value["timestamp_ms"]) - target_ms))
    return row if abs(float(row["timestamp_ms"]) - target_ms) <= PROFILE_TOLERANCE_MS else None


def _source_profile(
    tape: Any,
    spec: Mapping[str, Any],
    *,
    crossing_ms: float,
) -> dict[str, Any]:
    rows = _target_rows(tape, spec, role="inside")
    baseline_target_ms = crossing_ms - BASELINE_BEFORE_CROSSING_MS
    mid_target_ms = crossing_ms - MID_BEFORE_CROSSING_MS
    if baseline_target_ms < -1e-9 or mid_target_ms < -1e-9:
        raise RuntimeError("continuous tangential source checkpoint precedes actor birth")
    baseline = _nearest(rows, baseline_target_ms)
    mid = _nearest(rows, mid_target_ms)
    final = max(
        (row for row in rows if float(row["timestamp_ms"]) <= crossing_ms + 1e-9),
        key=lambda row: float(row["timestamp_ms"]),
        default=None,
    )
    window = [
        row
        for row in rows
        if baseline_target_ms - PROFILE_TOLERANCE_MS <= float(row["timestamp_ms"]) <= crossing_ms + 1e-9
    ]
    return {
        "clean_rows": len(rows),
        "track_ids": sorted({int(row["track_id"]) for row in window}),
        "baseline_target_ms": baseline_target_ms,
        "minus500_target_ms": mid_target_ms,
        "baseline": baseline,
        "minus500": mid,
        "final": final,
    }


def _raw_destination_support(perception: Mapping[str, Any], spec: Mapping[str, Any], *, crossing_ms: float) -> dict[str, Any]:
    matches = []
    for frame in perception["roles"]["outside"].get("raw_detector_timeline") or ():
        timestamp_ms = float(frame["timestamp_ms"])
        if not 0.0 <= timestamp_ms - crossing_ms <= DESTINATION_WINDOW_MS:
            continue
        frame_index = int(frame["frame_index"])
        target = _projected_bbox(spec, frame_index=frame_index, role="outside")
        if target is None:
            continue
        for candidate in frame.get("candidates") or ():
            iou = _bbox_iou(candidate["bbox_px"], target)
            if iou < RAW_IOU_MIN:
                continue
            matches.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "target_iou": iou,
                    "confidence": float(candidate["confidence"]),
                }
            )
    return {
        "supported": bool(matches),
        "count": len(matches),
        "first": None if not matches else matches[0],
        "max_target_iou": max((float(row["target_iou"]) for row in matches), default=None),
    }


def _prefix_pixel_hash(output: Path, manifest: Mapping[str, Any], *, branch_ms: float) -> tuple[str, int]:
    fps = float(manifest["fps"])
    last_frame = int(math.floor(branch_ms * fps / 1000.0 + 1e-9))
    rows = sorted(
        (row for row in manifest["images"] if int(row["source_frame"]) <= last_frame),
        key=lambda row: (int(row["source_frame"]), str(row["role"])),
    )
    digest = hashlib.sha256()
    for row in rows:
        image = cv2.imread(str(output / str(row["path"])), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("could not decode matched-prefix render frame")
        digest.update(f"{int(row['source_frame'])}:{row['role']}:{image.shape}\n".encode("utf-8"))
        digest.update(image.tobytes(order="C"))
    return digest.hexdigest(), len(rows)


def _render_branch(
    *,
    actor: Actor,
    branch: str,
    branch_ms: float,
    crossing_ms: float,
    width: int,
    height: int,
    output: Path,
    production: Any,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    spec = ro.build_owned_actor_render_spec(
        output_dir=output,
        actor=actor,
        direction="exit",
        fps=FPS,
        width=width,
        height=height,
        clip=CLIP,
        animation_glb=ASSET,
        post_actor_tail_ms=0.0,
    )
    if spec.get("animation_phase_offset_fraction") is not None:
        raise RuntimeError("schema-1 continuous fidelity must keep zero implicit gait phase")
    if str(spec["trajectory"].get("animation_phase_source")) != "path_distance_m":
        raise RuntimeError("continuous fidelity must use distance-driven gait phase")
    blender = ro.discover_blender(None)
    spec["renderer"] = {
        "blender_version": ro._blender_version(blender),
        "worker_sha256": sha256_file(ro.BLENDER_WORKER),
    }
    spec["diagnostic"] = {
        "kind": "rendered_continuous_tangential_fidelity",
        "branch": branch,
        "branch_ms": branch_ms,
        "animation_phase_offset_fraction": 0.0,
    }
    spec_path = output / "render-spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    render_metrics = ro._run_blender(blender, spec_path)
    manifest_path = output / "render-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("spec_sha256") != sha256_file(spec_path):
        raise RuntimeError("render manifest is not bound to continuous fidelity spec")
    tape, perception = ro._production_tape(output_dir=output, manifest=manifest, production=production)
    tape_path = output / "runtime-tape.json"
    ro._write_tape(tape_path, tape)
    perception_path = output / "perception-detail.json"
    perception_path.write_text(json.dumps(perception, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prefix_hash, prefix_images = _prefix_pixel_hash(output, manifest, branch_ms=branch_ms)
    return {
        "branch": branch,
        "resolution": [width, height],
        "source_frames": int(manifest["source_frames"]),
        "render_wall_seconds": float(render_metrics["wall_seconds"]),
        "animation_phase_offset_fraction": 0.0,
        "frame_set_sha256": ro.rendered_frame_set_sha256(output, manifest),
        "spec_sha256": sha256_file(spec_path),
        "manifest_sha256": sha256_file(manifest_path),
        "runtime_tape_sha256": sha256_file(tape_path),
        "perception_detail_sha256": sha256_file(perception_path),
        "observations": len(tape.observations),
        "profile": _source_profile(
            tape,
            spec,
            crossing_ms=crossing_ms,
        ),
        "raw_destination": _raw_destination_support(perception, spec, crossing_ms=crossing_ms),
        "prefix_pixel_sha256": prefix_hash,
        "prefix_images": prefix_images,
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "render_owner_sha256": sha256_file(ROOT / "pipeline/passage/training/rendered_observation.py"),
        "worlds_sha256": sha256_file(ROOT / "pipeline/passage/training/worlds.py"),
        "blender_worker_sha256": sha256_file(ro.BLENDER_WORKER),
        "asset_sha256": sha256_file(ASSET),
        "held_route_diagnosis_sha256": sha256_file(HELD_ROUTE_DIAGNOSIS),
    }


def _mechanism_checks(
    *,
    physical: Mapping[str, Any],
    positive: Mapping[str, Any],
    control: Mapping[str, Any],
) -> dict[str, bool]:
    pos = positive["profile"]
    ctl = control["profile"]
    return {
        "physical": bool(physical["pass"]),
        "prebranch_pixels_exact": positive["prefix_pixel_sha256"] == control["prefix_pixel_sha256"],
        "positive_source_baseline": pos["baseline"] is not None,
        "positive_source_minus500": pos["minus500"] is not None,
        "positive_source_final": pos["final"] is not None,
        "positive_source_single_track": len(pos["track_ids"]) == 1,
        "positive_source_narrows_by_minus500": (
            pos["baseline"] is not None
            and pos["minus500"] is not None
            and float(pos["minus500"]["width_fraction"]) < float(pos["baseline"]["width_fraction"])
        ),
        "positive_source_narrows_further_by_final": (
            pos["minus500"] is not None
            and pos["final"] is not None
            and float(pos["final"]["width_fraction"]) < float(pos["minus500"]["width_fraction"])
        ),
        "positive_raw_destination_support": bool(positive["raw_destination"]["supported"]),
        "control_source_baseline": ctl["baseline"] is not None,
        "control_prebranch_baseline_width_exact": (
            pos["baseline"] is not None
            and ctl["baseline"] is not None
            and abs(float(pos["baseline"]["width_fraction"]) - float(ctl["baseline"]["width_fraction"])) <= 1e-12
        ),
    }


def _pair_result(
    *,
    route_seed: int,
    split: str,
    width: int,
    height: int,
    output_prefix: str,
    production: Any,
) -> dict[str, Any]:
    positive_actor, control_actor, metadata = _pair(route_seed=route_seed, split=split)
    physical = _physical_summary(route_seed=route_seed, split=split)
    if not physical["pass"]:
        return {
            "route_seed": route_seed,
            "physical": physical,
            "rendered": False,
            "mechanism_pass": False,
            "checks": {"physical": False},
        }
    crossing_ms = float(metadata["crossing_ms"])
    positive = _render_branch(
        actor=positive_actor,
        branch="positive",
        branch_ms=float(metadata["branch_ms"]),
        crossing_ms=crossing_ms,
        width=width,
        height=height,
        output=OUTPUT_ROOT / f"{output_prefix}-{route_seed}-positive",
        production=production,
    )
    control = _render_branch(
        actor=control_actor,
        branch="control",
        branch_ms=float(metadata["branch_ms"]),
        crossing_ms=crossing_ms,
        width=width,
        height=height,
        output=OUTPUT_ROOT / f"{output_prefix}-{route_seed}-control",
        production=production,
    )
    checks = _mechanism_checks(
        physical=physical,
        positive=positive,
        control=control,
    )
    return {
        "route_seed": route_seed,
        "physical": physical,
        "rendered": True,
        "positive": positive,
        "control": control,
        "checks": checks,
        "mechanism_pass": all(checks.values()),
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    production = load_production_config()
    sources = source_bindings()
    with exclusive_heavy_job(ROOT, action="rendered-continuous-tangential-fidelity-v4-smoke"):
        pair = _pair_result(
            route_seed=TECHNICAL_ROUTE_SEED,
            split=TECHNICAL_SPLIT,
            width=TECHNICAL_SIZE[0],
            height=TECHNICAL_SIZE[1],
            output_prefix="rendered-continuous-tangential-fidelity-v4-smoke",
            production=production,
        )
    require_stable_source_binding(sources)
    prefix_exact = bool(
        pair.get("rendered")
        and pair["positive"]["prefix_pixel_sha256"]
        == pair["control"]["prefix_pixel_sha256"]
    )
    result = {
        "schema_version": 1,
        "kind": "passage_rendered_continuous_tangential_fidelity_smoke",
        "date": "2026-11-04",
        "technical_route_seed": TECHNICAL_ROUTE_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "pair": pair,
        "prefix_pixels_exact": prefix_exact,
        "pass": bool(pair["physical"]["pass"] and pair.get("rendered") and prefix_exact),
        "bindings": _bindings(),
        "policy": "Low-resolution smoke validates only the generator-owned continuous matched render/perception plumbing. Its mechanism score is diagnostic and does not select routes or gates.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    diagnosis = json.loads(HELD_ROUTE_DIAGNOSIS.read_text(encoding="utf-8"))
    if diagnosis.get("decision") != "close_historical_route_and_static_preroll_antecedent":
        raise RuntimeError("held-start route diagnosis changed")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        not smoke.get("pass")
        or int(smoke.get("technical_route_seed", -1)) != TECHNICAL_ROUTE_SEED
        or smoke.get("bindings") != _bindings()
    ):
        raise RuntimeError("continuous tangential smoke does not bind current helper")
    scientific_physical = [
        _physical_summary(route_seed=seed, split=SCIENTIFIC_SPLIT)
        for seed in SCIENTIFIC_ROUTE_SEEDS
    ]
    if not all(row["pass"] for row in scientific_physical):
        raise RuntimeError("one or more frozen scientific routes fail physical construction")
    return {
        "schema_version": 3,
        "kind": "passage_rendered_continuous_tangential_fidelity_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_full_resolution_continuous_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Do fresh generator-owned tangential pairs retain a tracked, gradually narrowing source plus raw destination support when their first moving segment is extended only enough to provide continuous motion from frame zero through the -1.5 s source checkpoint?",
        "protocol": {
            "fps": FPS,
            "resolution": list(SCIENTIFIC_SIZE),
            "clip": CLIP,
            "animation_phase_offset_fraction": 0.0,
            "phase_source": "path_distance_m",
            "technical_route_seed": TECHNICAL_ROUTE_SEED,
            "scientific_route_seeds": list(SCIENTIFIC_ROUTE_SEEDS),
            "scientific_split": SCIENTIFIC_SPLIT,
            "target_crossing_ms": TARGET_CROSSING_MS,
            "baseline_before_crossing_ms": BASELINE_BEFORE_CROSSING_MS,
            "mid_before_crossing_ms": MID_BEFORE_CROSSING_MS,
            "profile_tolerance_ms": PROFILE_TOLERANCE_MS,
            "track_iou_min": TRACK_IOU_MIN,
            "raw_iou_min": RAW_IOU_MIN,
            "destination_window_ms": DESTINATION_WINDOW_MS,
            "minimum_ideal_prebaseline_frames": MIN_IDEAL_PREBASELINE_FRAMES,
            "route_owner": "generate_tangential_edge_transfer_worlds",
            "lead_in_rule": "extend the first moving segment backward at generator-owned speed until the positive exit occurs at target_crossing_ms",
            "route_selection": "all three predeclared scientific seeds are rendered; no detector, tracker or Passage value selects or replaces a seed",
            "scientific_physical": scientific_physical,
        },
        "gate": GATE,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "antecedent": str(HELD_ROUTE_DIAGNOSIS.relative_to(ROOT)).replace("\\", "/"),
        "bindings": _bindings(),
        "owner_sources": source_bindings(),
        "if_passes": "Authorize one separately frozen crowded close composition using this continuous source owner before any Passage, detector or TrackTrack change.",
        "if_fails": "Close this continuous lead-in construction. Do not tune route seeds, lead duration, gait phase, detector, TrackTrack or Passage on the consumed full-resolution pairs.",
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("protocol", "gate", "bindings", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"continuous tangential freeze mismatch: {key}")
    production = load_production_config()
    sources = source_bindings()
    pairs: list[dict[str, Any]] = []
    with exclusive_heavy_job(ROOT, action="rendered-continuous-tangential-fidelity-v4"):
        for route_seed in SCIENTIFIC_ROUTE_SEEDS:
            pairs.append(
                _pair_result(
                    route_seed=route_seed,
                    split=SCIENTIFIC_SPLIT,
                    width=SCIENTIFIC_SIZE[0],
                    height=SCIENTIFIC_SIZE[1],
                    output_prefix="rendered-continuous-tangential-fidelity-v4-scientific",
                    production=production,
                )
            )
    require_stable_source_binding(sources)
    physical_pass = all(bool(pair["physical"]["pass"]) for pair in pairs)
    prefix_pass = all(
        bool(
            pair.get("rendered")
            and pair["positive"]["prefix_pixel_sha256"]
            == pair["control"]["prefix_pixel_sha256"]
        )
        for pair in pairs
    )
    mechanism_count = sum(bool(pair.get("mechanism_pass")) for pair in pairs)
    gate = {
        "pass": bool(
            len(pairs) == int(GATE["pair_count"])
            and physical_pass
            and prefix_pass
            and mechanism_count >= int(GATE["minimum_mechanism_pairs"])
        ),
        "pair_count": len(pairs),
        "mechanism_pairs": mechanism_count,
        "all_physical_pairs": physical_pass,
        "all_prebranch_pixels_exact": prefix_pass,
    }
    result = {
        "schema_version": 3,
        "kind": "passage_rendered_continuous_tangential_fidelity",
        "date": "2026-11-04",
        "decision": "continuous_tangential_rgb_mechanism_pass" if gate["pass"] else "continuous_tangential_rgb_mechanism_fail",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "scientific_route_seeds": list(SCIENTIFIC_ROUTE_SEEDS),
        "seed_disposition": {str(seed): "consumed_scientific_do_not_reuse" for seed in SCIENTIFIC_ROUTE_SEEDS},
        "pairs": pairs,
        "gate": gate,
        "bindings": _bindings(),
        "policy": "Full-resolution synthetic RGB observation-fidelity census only. Every route seed was frozen before rendering; Passage is not scored and zero gait phase is fixed.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({"decision": result["decision"], "gate": result["gate"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
