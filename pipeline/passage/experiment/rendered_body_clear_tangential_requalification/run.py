"""Requalify the isolated rendered tangential edge route after heading repair.

The historical full-resolution render used a stationary goal-walk heading that
was inherited from the future exit tail. This experiment keeps its physical
center path but renders a matched exit/turnback pair with causal headings and
the schema-1 owned-actor renderer, whose distance-driven gait starts at phase
zero. Passage is not instantiated or scored.
"""
from __future__ import annotations

import argparse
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
    truth_for_crowded_world,
)
from pipeline.runtime.config import load_production_config


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-requalification-v1-freeze-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-requalification-v1-smoke-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-requalification-v1-20261104.json"
OUTPUT_ROOT = ROOT / "pipeline/passage/training/output/rendered-observation"
ASSET = ROOT / "pipeline/passage/training/assets/human-motion/locomotion.glb"
PRIOR_RGB = ROOT / "pipeline/passage/benchmark/receipts/rendered-body-clear-tangential-fidelity-20261104.json"
V3_DIAGNOSIS = ROOT / "pipeline/passage/benchmark/receipts/rendered-crowded-close-edge-fidelity-v3-source-loss-diagnosis-20261104.json"

FPS = 15.0
TECHNICAL_SIZE = (640, 360)
SCIENTIFIC_SIZE = (1920, 1080)
CLIP = "Walk_Loop"
SOURCE_PRE_ROLL_MS = 2200.0
TAIL_WAIT_MS = 700.0
SPEED_M_S = 1.0
ACTOR_HEIGHT_M = 1.72
CONTROL_RETREAT_DX_M = 1.45
BASELINE_OFFSET_MS = -1500.0
MID_OFFSET_MS = -500.0
PROFILE_TOLERANCE_MS = 150.0
TRACK_IOU_MIN = 0.50
RAW_IOU_MIN = 0.30
DESTINATION_WINDOW_MS = 1500.0

GATE = {
    "positive_truth_count": 1,
    "control_truth_count": 0,
    "positive_path_clear": True,
    "control_path_clear": True,
    "equal_actor_duration": True,
    "prebranch_pixels_exact": True,
    "positive_source_baseline_required": True,
    "positive_source_minus500_required": True,
    "positive_source_final_required": True,
    "positive_source_single_track": True,
    "positive_source_narrows_by_minus500": True,
    "positive_source_narrows_further_by_final": True,
    "positive_raw_destination_support": True,
    "control_source_baseline_required": True,
    "control_source_minus500_required": True,
    "control_source_single_track": True,
    "control_prebranch_widths_exact": True,
}


def _prior_payload() -> dict[str, Any]:
    payload = json.loads(PRIOR_RGB.read_text(encoding="utf-8"))
    route = payload.get("route") or {}
    if abs(float(route.get("actor_height_m", float("nan"))) - ACTOR_HEIGHT_M) > 1e-9:
        raise RuntimeError("historical rendered route actor height changed")
    if abs(float(route.get("speed_m_s", float("nan"))) - SPEED_M_S) > 1e-9:
        raise RuntimeError("historical rendered route speed changed")
    if abs(float(route.get("source_pre_roll_ms", float("nan"))) - SOURCE_PRE_ROLL_MS) > 1e-9:
        raise RuntimeError("historical rendered route pre-roll changed")
    if abs(float(route.get("tail_wait_ms", float("nan"))) - TAIL_WAIT_MS) > 1e-9:
        raise RuntimeError("historical rendered route tail wait changed")
    points = route.get("points") or ()
    if len(points) != 8:
        raise RuntimeError("historical rendered route point count changed")
    return payload


def _positive_points() -> tuple[tuple[float, float], ...]:
    payload = _prior_payload()
    return tuple((float(row[0]), float(row[1])) for row in payload["route"]["points"])


def _control_points() -> tuple[tuple[float, float], ...]:
    positive = _positive_points()
    prefix = positive[:-2]
    anchor = prefix[-1]
    tail_distance = math.dist(anchor, positive[-2]) + math.dist(positive[-2], positive[-1])
    if CONTROL_RETREAT_DX_M >= tail_distance:
        raise RuntimeError("control retreat exceeds matched positive tail length")
    retreat_dy = math.sqrt(tail_distance * tail_distance - CONTROL_RETREAT_DX_M * CONTROL_RETREAT_DX_M)
    return (*prefix, (anchor[0] + CONTROL_RETREAT_DX_M, anchor[1] + retreat_dy))


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(math.dist(left, right) / SPEED_M_S * 1000.0 for left, right in zip(points, points[1:]))
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows: list[tuple[float, float, float]] = [
        (0.0, *points[0]),
        (SOURCE_PRE_ROLL_MS / duration_ms, *points[0]),
    ]
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:]):
        elapsed_ms += math.dist(left, right) / SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _actor(*, control: bool) -> Actor:
    points = _control_points() if control else _positive_points()
    route = _timed_route(points)
    duration_ms = SOURCE_PRE_ROLL_MS + sum(
        math.dist(left, right) / SPEED_M_S * 1000.0 for left, right in zip(points, points[1:])
    ) + TAIL_WAIT_MS
    return Actor(
        actor_id="primary-edge",
        scenario="goal_walk",
        x=float(points[0][0]),
        height=ACTOR_HEIGHT_M,
        start_ms=0.0,
        end_ms=duration_ms,
        floor_trajectory=route,
    )


def _branch_ms() -> float:
    prefix = _positive_points()[:-2]
    return SOURCE_PRE_ROLL_MS + sum(
        math.dist(left, right) / SPEED_M_S * 1000.0 for left, right in zip(prefix, prefix[1:])
    )


def _path_clear(points: Sequence[tuple[float, float]]) -> bool:
    scene = Scene()
    return all(
        _wall_clear(left, right, _TANGENTIAL_BODY_CLEARANCE_M, scene)
        for left, right in zip(points, points[1:])
    )


def _physical_summary() -> dict[str, Any]:
    positive = _actor(control=False)
    control = _actor(control=True)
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
    prefix_last_frame = int(math.floor(_branch_ms() * FPS / 1000.0 + 1e-9))
    positive_truth = tuple(truth_for_crowded_world(CrowdedWorld("requal-positive", "technical", 1, "exit", (positive,), Scene())))
    control_truth = tuple(truth_for_crowded_world(CrowdedWorld("requal-control", "technical", 1, "turnback", (control,), Scene())))
    checks = {
        "positive_truth_count": len(positive_truth) == GATE["positive_truth_count"],
        "control_truth_count": len(control_truth) == GATE["control_truth_count"],
        "positive_path_clear": _path_clear(_positive_points()),
        "control_path_clear": _path_clear(_control_points()),
        "equal_actor_duration": abs(float(positive.end_ms) - float(control.end_ms)) <= 1e-9,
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
        "branch_ms": _branch_ms(),
        "positive_duration_ms": float(positive.end_ms),
        "control_duration_ms": float(control.end_ms),
        "positive_truth": [
            {"actor_id": row.actor_id, "direction": row.direction, "timestamp_ms": float(row.timestamp_ms)}
            for row in positive_truth
        ],
        "control_truth": [
            {"actor_id": row.actor_id, "direction": row.direction, "timestamp_ms": float(row.timestamp_ms)}
            for row in control_truth
        ],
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


def _source_profile(tape: Any, spec: Mapping[str, Any], *, crossing_ms: float) -> dict[str, Any]:
    rows = _target_rows(tape, spec, role="inside")
    baseline = _nearest(rows, crossing_ms + BASELINE_OFFSET_MS)
    mid = _nearest(rows, crossing_ms + MID_OFFSET_MS)
    final = max(
        (row for row in rows if float(row["timestamp_ms"]) <= crossing_ms + 1e-9),
        key=lambda row: float(row["timestamp_ms"]),
        default=None,
    )
    window = [
        row
        for row in rows
        if crossing_ms + BASELINE_OFFSET_MS - PROFILE_TOLERANCE_MS <= float(row["timestamp_ms"]) <= crossing_ms + 1e-9
    ]
    return {
        "clean_rows": len(rows),
        "track_ids": sorted({int(row["track_id"]) for row in window}),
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


def _render_branch(*, control: bool, width: int, height: int, output: Path, production: Any) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    actor = _actor(control=control)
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
        raise RuntimeError("schema-1 requalification must keep zero implicit gait phase")
    if str(spec["trajectory"].get("animation_phase_source")) != "path_distance_m":
        raise RuntimeError("requalification must use distance-driven gait phase")
    blender = ro.discover_blender(None)
    spec["renderer"] = {
        "blender_version": ro._blender_version(blender),
        "worker_sha256": sha256_file(ro.BLENDER_WORKER),
    }
    spec["diagnostic"] = {
        "kind": "rendered_body_clear_tangential_requalification",
        "branch": "control" if control else "positive",
        "branch_ms": _branch_ms(),
        "animation_phase_offset_fraction": 0.0,
    }
    spec_path = output / "render-spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    render_metrics = ro._run_blender(blender, spec_path)
    manifest_path = output / "render-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("spec_sha256") != sha256_file(spec_path):
        raise RuntimeError("render manifest is not bound to requalification spec")
    tape, perception = ro._production_tape(output_dir=output, manifest=manifest, production=production)
    tape_path = output / "runtime-tape.json"
    ro._write_tape(tape_path, tape)
    perception_path = output / "perception-detail.json"
    perception_path.write_text(json.dumps(perception, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prefix_hash, prefix_images = _prefix_pixel_hash(output, manifest, branch_ms=_branch_ms())
    crossing_ms = (
        float(_physical_summary()["positive_truth"][0]["timestamp_ms"])
        if not control
        else float(_physical_summary()["positive_truth"][0]["timestamp_ms"])
    )
    return {
        "branch": "control" if control else "positive",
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
        "profile": _source_profile(tape, spec, crossing_ms=crossing_ms),
        "raw_destination": _raw_destination_support(perception, spec, crossing_ms=crossing_ms),
        "prefix_pixel_sha256": prefix_hash,
        "prefix_images": prefix_images,
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "render_owner_sha256": sha256_file(ROOT / "pipeline/passage/training/rendered_observation.py"),
        "blender_worker_sha256": sha256_file(ro.BLENDER_WORKER),
        "asset_sha256": sha256_file(ASSET),
        "prior_rgb_sha256": sha256_file(PRIOR_RGB),
        "v3_diagnosis_sha256": sha256_file(V3_DIAGNOSIS),
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    physical = _physical_summary()
    if not physical["pass"]:
        raise RuntimeError(f"requalification physical smoke failed: {physical}")
    production = load_production_config()
    sources = source_bindings()
    with exclusive_heavy_job(ROOT, action="rendered-body-clear-tangential-requalification-smoke"):
        positive = _render_branch(
            control=False,
            width=TECHNICAL_SIZE[0],
            height=TECHNICAL_SIZE[1],
            output=OUTPUT_ROOT / "rendered-body-clear-tangential-requalification-v1-smoke-positive",
            production=production,
        )
        control = _render_branch(
            control=True,
            width=TECHNICAL_SIZE[0],
            height=TECHNICAL_SIZE[1],
            output=OUTPUT_ROOT / "rendered-body-clear-tangential-requalification-v1-smoke-control",
            production=production,
        )
    require_stable_source_binding(sources)
    prefix_exact = positive["prefix_pixel_sha256"] == control["prefix_pixel_sha256"]
    result = {
        "schema_version": 1,
        "kind": "passage_rendered_body_clear_tangential_requalification_smoke",
        "date": "2026-11-04",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "physical": physical,
        "positive": positive,
        "control": control,
        "prefix_pixels_exact": prefix_exact,
        "pass": physical["pass"] and prefix_exact and positive["observations"] > 0 and control["observations"] > 0,
        "bindings": _bindings(),
        "policy": "Low-resolution deterministic zero-phase smoke validates only matched render/perception plumbing. It does not qualify the source-edge mechanism.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    prior = _prior_payload()
    diagnosis = json.loads(V3_DIAGNOSIS.read_text(encoding="utf-8"))
    if diagnosis.get("decision") != "close_exact_v3_and_requalify_isolated_corrected_owner":
        raise RuntimeError("V3 source-loss diagnosis changed")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if not smoke.get("pass") or smoke.get("bindings") != _bindings():
        raise RuntimeError("requalification smoke does not bind current helper")
    return {
        "schema_version": 1,
        "kind": "passage_rendered_body_clear_tangential_requalification_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_full_resolution_requalification",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Does the historical body-clear edge center path still produce a tracked, gradually narrowing source and raw destination support after removing future-tail heading leakage, with fixed zero gait phase and an exact shared-prefix turnback control?",
        "protocol": {
            "fps": FPS,
            "resolution": list(SCIENTIFIC_SIZE),
            "clip": CLIP,
            "animation_phase_offset_fraction": 0.0,
            "phase_source": "path_distance_m",
            "source_pre_roll_ms": SOURCE_PRE_ROLL_MS,
            "tail_wait_ms": TAIL_WAIT_MS,
            "speed_m_s": SPEED_M_S,
            "actor_height_m": ACTOR_HEIGHT_M,
            "control_retreat_dx_m": CONTROL_RETREAT_DX_M,
            "baseline_offset_ms": BASELINE_OFFSET_MS,
            "mid_offset_ms": MID_OFFSET_MS,
            "profile_tolerance_ms": PROFILE_TOLERANCE_MS,
            "track_iou_min": TRACK_IOU_MIN,
            "raw_iou_min": RAW_IOU_MIN,
            "destination_window_ms": DESTINATION_WINDOW_MS,
            "positive_points": [list(row) for row in _positive_points()],
            "control_points": [list(row) for row in _control_points()],
        },
        "gate": GATE,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "antecedents": {
            "historical_rgb": str(PRIOR_RGB.relative_to(ROOT)).replace("\\", "/"),
            "historical_decision": prior.get("decision"),
            "v3_source_loss_diagnosis": str(V3_DIAGNOSIS.relative_to(ROOT)).replace("\\", "/"),
        },
        "bindings": _bindings(),
        "owner_sources": source_bindings(),
        "if_passes": "Authorize one separately frozen independent 20 FPS zero-phase matched pair before any new crowd composition or training change.",
        "if_fails": "Close this historical center path under the corrected RGB owner. Do not tune heading, gait phase, route geometry, detector, tracker or Passage on the consumed full-resolution render.",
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
            raise RuntimeError(f"requalification freeze mismatch: {key}")
    physical = _physical_summary()
    production = load_production_config()
    sources = source_bindings()
    with exclusive_heavy_job(ROOT, action="rendered-body-clear-tangential-requalification"):
        positive = _render_branch(
            control=False,
            width=SCIENTIFIC_SIZE[0],
            height=SCIENTIFIC_SIZE[1],
            output=OUTPUT_ROOT / "rendered-body-clear-tangential-requalification-v1-scientific-positive",
            production=production,
        )
        control = _render_branch(
            control=True,
            width=SCIENTIFIC_SIZE[0],
            height=SCIENTIFIC_SIZE[1],
            output=OUTPUT_ROOT / "rendered-body-clear-tangential-requalification-v1-scientific-control",
            production=production,
        )
    require_stable_source_binding(sources)
    pos = positive["profile"]
    ctl = control["profile"]
    checks = dict(physical["checks"])
    checks.update(
        {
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
            "control_source_minus500": ctl["minus500"] is not None,
            "control_source_single_track": len(ctl["track_ids"]) == 1,
            "control_prebranch_widths_exact": (
                pos["baseline"] is not None
                and pos["minus500"] is not None
                and ctl["baseline"] is not None
                and ctl["minus500"] is not None
                and abs(float(pos["baseline"]["width_fraction"]) - float(ctl["baseline"]["width_fraction"])) <= 1e-12
                and abs(float(pos["minus500"]["width_fraction"]) - float(ctl["minus500"]["width_fraction"])) <= 1e-12
            ),
        }
    )
    gate = {"pass": all(checks.values()), "checks": checks}
    result = {
        "schema_version": 1,
        "kind": "passage_rendered_body_clear_tangential_requalification",
        "date": "2026-11-04",
        "decision": "corrected_isolated_rgb_mechanism_pass" if gate["pass"] else "corrected_isolated_rgb_mechanism_fail",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "physical": physical,
        "positive": positive,
        "control": control,
        "gate": gate,
        "bindings": _bindings(),
        "policy": "Full-resolution synthetic RGB perception requalification only. Passage is not scored and zero gait phase is fixed before rendering.",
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
