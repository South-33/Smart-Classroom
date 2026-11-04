"""Full-resolution matched RGB diagnostic for tangential close exits.

This is a synthetic information gate, not a training family. It combines the
previously qualified full-resolution body-clear tangential source route with
two ordinary close exits. Positive and turnback worlds share the exact source
prefix, ordinary actors, source clock, animation phases, and camera payload.
Production detector, TrackTrack, pose, and frozen P065 consume rendered RGB.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

from pipeline.passage.scene_crossing import SceneCrossingRuntime
from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.physical_worlds import (
    Camera,
    Scene,
    articulated_body_points,
    project_body,
)
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    TruthEvent as ScoringTruthEvent,
    _match_events_to_truth,
    _score_settled_events,
)
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    actor_state,
    truth_for_crowded_world,
)


ROOT = Path(__file__).resolve().parents[4]
P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
QUALIFIED_RGB = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "rendered-body-clear-tangential-fidelity-20261104.json"
)
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/rendered-tangential-close-fidelity-v2-freeze-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/rendered-tangential-close-fidelity-v2-smoke-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/rendered-tangential-close-fidelity-v2-20261104.json"
OUTPUT_ROOT = ROOT / "pipeline/passage/training/output/rendered-observation/tangential-close-fidelity-v2"

TECHNICAL_SEED = 2026119147
SCIENTIFIC_SEED = 2026119140
PAIR_COUNT = 2
SOURCE_FPS = (15.0, 20.0)
WIDTH = 1920
HEIGHT = 1080
CLIP = "Walk_Loop"
TARGET_HEIGHT_M = 1.72
TARGET_SPEED_M_S = 1.0
SOURCE_PRE_ROLL_MS = 2200.0
TAIL_WAIT_MS = 700.0
ARC_STEPS = 6
QUALIFIED_RGB_ROUTE = (
    (2.589776906588168, 0.3862830010556437),
    (2.488890334546062, 0.38671342397627106),
    (2.3855773817036057, 0.37455053292673823),
    (2.2811163412709403, 0.34948497564747005),
    (2.176814924893962, 0.3113252169623274),
    (2.074, 0.26),
    (2.074, 0.0),
    (2.424, -1.20),
)
ORDINARY_DURATION_MS = 3900.0
TARGET_DELAY_MS = (3000.0, 3600.0)
FIRST_TO_TARGET_MS = (1250.0, 1350.0)
SECOND_TO_TARGET_MS = (600.0, 700.0)
# Keep both ordinary exits on the opposite, body-clear doorway side. The
# earlier right-side ranges intersected the target's shared source arc before
# any render; this lane split keeps the close timing while preserving >=0.20 m
# physical separation in technical construction checks.
FIRST_X_M = (1.90, 1.96)
SECOND_X_M = (1.99, 2.05)
ORDINARY_HEIGHT_M = (1.55, 1.94)
PHYSICAL_CLEARANCE_M = 0.20
PHYSICAL_CHECK_STEP_MS = 20.0
PROFILE_TOLERANCE_MS = 150.0
BASELINE_OFFSET_MS = -1500.0
MID_OFFSET_MS = -500.0
TARGET_IOU_MIN = 0.15

GATE = {
    "pairs": PAIR_COUNT,
    "positive_truth_count": 3,
    "control_truth_count": 2,
    "physical_clearance_min_m": PHYSICAL_CLEARANCE_M,
    "positive_all_truth_physically_supported": True,
    "control_all_truth_physically_supported": True,
    "positive_target_source_profile": True,
    "control_target_source_profile": True,
    "positive_target_destination_track": True,
    "positive_target_missed": True,
    "positive_ordinary_both_matched": True,
    "positive_extra_events_max": 0,
    "control_ordinary_both_matched": True,
    "control_extra_events_max": 0,
}


@dataclass(frozen=True, slots=True)
class Pair:
    index: int
    positive: CrowdedWorld
    control: CrowdedWorld
    target_actor_id: str
    ordinary_actor_ids: tuple[str, str]
    target_truth_ms: float
    branch_ms: float
    fps: float
    physical_min_distance_m: float


def _assert_qualified_route() -> dict[str, Any]:
    payload = json.loads(QUALIFIED_RGB.read_text(encoding="utf-8"))
    route = payload.get("route") or {}
    points = tuple(
        (float(row[0]), float(row[1]))
        for row in route.get("points", ())
    )
    if points != QUALIFIED_RGB_ROUTE:
        raise RuntimeError("qualified RGB route points changed")
    expected = {
        "actor_height_m": TARGET_HEIGHT_M,
        "source_pre_roll_ms": SOURCE_PRE_ROLL_MS,
        "speed_m_s": TARGET_SPEED_M_S,
        "tail_wait_ms": TAIL_WAIT_MS,
    }
    for key, value in expected.items():
        if abs(float(route.get(key, float("nan"))) - float(value)) > 1e-9:
            raise RuntimeError(f"qualified RGB route {key} changed")
    return payload


def _source_prefix() -> tuple[tuple[float, float], ...]:
    return tuple(QUALIFIED_RGB_ROUTE[:ARC_STEPS])


def _positive_points() -> tuple[tuple[float, float], ...]:
    return tuple(QUALIFIED_RGB_ROUTE)


def _control_points() -> tuple[tuple[float, float], ...]:
    prefix = _source_prefix()
    anchor = prefix[-1]
    crossing = QUALIFIED_RGB_ROUTE[ARC_STEPS]
    outside = QUALIFIED_RGB_ROUTE[ARC_STEPS + 1]
    positive_tail = (
        math.dist(anchor, crossing)
        + math.dist(crossing, outside)
    )
    return (*prefix, (anchor[0], anchor[1] + positive_tail))


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(
        math.dist(left, right) / TARGET_SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:])
    )
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows = [(0.0, *points[0]), (SOURCE_PRE_ROLL_MS / duration_ms, *points[0])]
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:]):
        elapsed_ms += math.dist(left, right) / TARGET_SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _target_actor(*, actor_id: str, control: bool, delay_ms: float) -> tuple[Actor, float]:
    points = _control_points() if control else _positive_points()
    route = _timed_route(points)
    travel_ms = sum(
        math.dist(left, right) / TARGET_SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:])
    )
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    actor = Actor(
        actor_id=actor_id,
        scenario="goal_walk",
        x=points[0][0],
        height=TARGET_HEIGHT_M,
        start_ms=float(delay_ms),
        end_ms=float(delay_ms) + duration_ms,
        floor_trajectory=route,
    )
    # Route rows contain t=0, the held source start, then one row for each
    # remaining prefix point. The final shared inside anchor is therefore at
    # index ARC_STEPS; positive/control paths diverge only after this row.
    branch_ms = float(delay_ms) + float(route[ARC_STEPS][0]) * duration_ms
    return actor, branch_ms


def _ordinary_crossing_offset_ms() -> float:
    actor = Actor("offset", "exit", 2.80, 1.70, 0.0, ORDINARY_DURATION_MS)
    world = CrowdedWorld("offset", "technical", 1, "offset", (actor,), Scene())
    truth = truth_for_crowded_world(world)
    if len(truth) != 1:
        raise RuntimeError("ordinary crossing primitive changed")
    return float(truth[0].timestamp_ms)


ORDINARY_CROSSING_OFFSET_MS = _ordinary_crossing_offset_ms()


def _physical_min_distance(world: CrowdedWorld) -> float:
    minimum = math.inf
    timestamp_ms = 0.0
    end_ms = max(float(actor.end_ms) for actor in world.actors)
    while timestamp_ms <= end_ms + 1e-9:
        active = []
        for actor in world.actors:
            state = actor_state(actor, timestamp_ms)
            if state is not None:
                active.append(state[0])
        for left in range(len(active)):
            for right in range(left + 1, len(active)):
                minimum = min(minimum, math.dist(active[left][:2], active[right][:2]))
        timestamp_ms += PHYSICAL_CHECK_STEP_MS
    return float(minimum)


def _build_pairs(*, seed: int, count: int) -> tuple[Pair, ...]:
    output = []
    for index in range(count):
        rng = random.Random(int(seed) ^ (index * 0x9E3779B1))
        target_id = f"rgb-close-{index:02d}-target"
        delay_ms = rng.uniform(*TARGET_DELAY_MS)
        positive_target, branch_ms = _target_actor(actor_id=target_id, control=False, delay_ms=delay_ms)
        control_target, control_branch_ms = _target_actor(actor_id=target_id, control=True, delay_ms=delay_ms)
        if abs(branch_ms - control_branch_ms) > 1e-6:
            raise RuntimeError("matched target branch clocks diverged")
        temporary = CrowdedWorld(
            f"rgb-close-{index:02d}-target-only", "rendered", seed + index,
            "rendered_tangential_target", (positive_target,), Scene(),
        )
        target_truth = truth_for_crowded_world(temporary)
        if len(target_truth) != 1 or target_truth[0].direction != "exit":
            raise RuntimeError("rendered tangential target lost exit truth")
        target_ms = float(target_truth[0].timestamp_ms)
        ids = (f"rgb-close-{index:02d}-ordinary-a", f"rgb-close-{index:02d}-ordinary-b")
        positive = control = None
        minimum = -math.inf
        for attempt in range(32):
            placement = random.Random(
                int(seed) ^ (index * 0x9E3779B1) ^ ((attempt + 1) * 0x85EBCA77)
            )
            gaps = (
                placement.uniform(*FIRST_TO_TARGET_MS),
                placement.uniform(*SECOND_TO_TARGET_MS),
            )
            starts = tuple(
                target_ms - gap - ORDINARY_CROSSING_OFFSET_MS for gap in gaps
            )
            if min(starts) < 0.0:
                continue
            ordinary = (
                Actor(ids[0], "exit", placement.uniform(*FIRST_X_M), placement.uniform(*ORDINARY_HEIGHT_M), starts[0], starts[0] + ORDINARY_DURATION_MS),
                Actor(ids[1], "exit", placement.uniform(*SECOND_X_M), placement.uniform(*ORDINARY_HEIGHT_M), starts[1], starts[1] + ORDINARY_DURATION_MS),
            )
            candidate_positive = CrowdedWorld(
                f"rendered-tangential-close-{seed}-{index}-positive", "rendered", seed + index,
                "rendered_tangential_close_exit", (positive_target, *ordinary), Scene(),
            )
            candidate_control = CrowdedWorld(
                f"rendered-tangential-close-{seed}-{index}-control", "rendered", seed + index,
                "rendered_tangential_close_turnback", (control_target, *ordinary), Scene(),
            )
            candidate_minimum = min(
                _physical_min_distance(candidate_positive),
                _physical_min_distance(candidate_control),
            )
            if candidate_minimum >= PHYSICAL_CLEARANCE_M - 1e-9:
                positive, control, minimum = (
                    candidate_positive,
                    candidate_control,
                    candidate_minimum,
                )
                break
        if positive is None or control is None:
            raise RuntimeError("could not construct a physically clear rendered close pair")
        pos_truth = sorted(truth_for_crowded_world(positive), key=lambda row: row.timestamp_ms)
        ctl_truth = sorted(truth_for_crowded_world(control), key=lambda row: row.timestamp_ms)
        if len(pos_truth) != 3 or len(ctl_truth) != 2:
            raise RuntimeError("rendered matched pair truth count changed")
        if max(abs(pos_truth[i].timestamp_ms - ctl_truth[i].timestamp_ms) for i in range(2)) > 1e-6:
            raise RuntimeError("rendered ordinary truth timing diverged")
        output.append(Pair(index, positive, control, target_id, ids, target_ms, branch_ms, SOURCE_FPS[index % len(SOURCE_FPS)], minimum))
    return tuple(output)


def _camera(role: str) -> Camera:
    payload = rendered.active_camera_payload()[role]
    return Camera(
        slot_id=str(payload["slot_id"]), role=role,
        origin=tuple(float(v) for v in payload["origin"]),
        forward=tuple(float(v) for v in payload["forward"]),
        hfov_deg=float(payload["hfov_deg"]), hfov_source=str(payload["hfov_source"]),
        width=WIDTH, height=HEIGHT,
    )


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx1, ly1, lx2, ly2 = (float(v) for v in left)
    rx1, ry1, rx2, ry2 = (float(v) for v in right)
    ix = max(0.0, min(lx2, rx2) - max(lx1, rx1))
    iy = max(0.0, min(ly2, ry2) - max(ly1, ry1))
    inter = ix * iy
    union = max(1e-9, (lx2-lx1)*(ly2-ly1) + (rx2-rx1)*(ry2-ry1) - inter)
    return inter / union


def _target_rows(tape: Any, world: CrowdedWorld, actor_id: str, role: str) -> list[dict[str, Any]]:
    actor = next(actor for actor in world.actors if actor.actor_id == actor_id)
    camera = _camera(role)
    grouped: dict[float, list[Mapping[str, Any]]] = {}
    for row in tape.observations:
        if str(row["camera_role"]) == role:
            grouped.setdefault(float(row["timestamp_ms"]), []).append(row)
    output = []
    for timestamp_ms, rows in sorted(grouped.items()):
        state = actor_state(actor, timestamp_ms)
        if state is None:
            continue
        position, heading = state
        body = articulated_body_points(position, height=actor.height, heading=heading, gait_phase=0.0)
        projected = project_body(camera, body, world.scene)
        if projected is None:
            continue
        best = max(rows, key=lambda row: _iou(row["bbox"], projected.bbox))
        overlap = _iou(best["bbox"], projected.bbox)
        if overlap < TARGET_IOU_MIN:
            continue
        box = [float(v) for v in best["bbox"]]
        output.append({
            "timestamp_ms": timestamp_ms,
            "local_track_id": int(best["local_track_id"]),
            "iou": overlap,
            "width_fraction": max(0.0, box[2]-box[0]) / WIDTH,
            "height_fraction": max(0.0, box[3]-box[1]) / HEIGHT,
            "confidence": float(best["detection_confidence"]),
        })
    return output


def _nearest(rows: Sequence[Mapping[str, Any]], target_ms: float) -> Mapping[str, Any] | None:
    if not rows:
        return None
    row = min(rows, key=lambda value: abs(float(value["timestamp_ms"]) - target_ms))
    return row if abs(float(row["timestamp_ms"]) - target_ms) <= PROFILE_TOLERANCE_MS else None


def _profile(tape: Any, world: CrowdedWorld, actor_id: str, center_ms: float, branch_ms: float) -> dict[str, Any]:
    source = [row for row in _target_rows(tape, world, actor_id, "inside") if float(row["timestamp_ms"]) <= branch_ms + 1e-9]
    destination = [row for row in _target_rows(tape, world, actor_id, "outside") if float(row["timestamp_ms"]) >= center_ms - 1e-9]
    baseline = _nearest(source, center_ms + BASELINE_OFFSET_MS)
    mid = _nearest(source, center_ms + MID_OFFSET_MS)
    final = source[-1] if source else None
    widths = {
        "baseline": None if baseline is None else float(baseline["width_fraction"]),
        "minus500": None if mid is None else float(mid["width_fraction"]),
        "final_prefix": None if final is None else float(final["width_fraction"]),
    }
    narrowing = bool(
        widths["baseline"] is not None and widths["minus500"] is not None and widths["final_prefix"] is not None
        and widths["minus500"] < widths["baseline"]
        and widths["final_prefix"] < widths["minus500"]
    )
    return {
        "source_rows": len(source), "destination_rows": len(destination),
        "source_track_ids": sorted({int(row["local_track_id"]) for row in source}),
        "destination_track_ids": sorted({int(row["local_track_id"]) for row in destination}),
        "widths": widths, "narrowing": narrowing,
        "final_source_from_target_ms": None if final is None else float(final["timestamp_ms"]) - center_ms,
        "destination_first_from_target_ms": None if not destination else float(destination[0]["timestamp_ms"]) - center_ms,
        "matched_iou_min": min((float(row["iou"]) for row in source), default=None),
    }


def _physical_support(world: CrowdedWorld) -> dict[str, bool]:
    cameras = {role: _camera(role) for role in ("inside", "outside")}
    result = {}
    for truth in truth_for_crowded_world(world):
        actor = next(actor for actor in world.actors if actor.actor_id == truth.actor_id)
        source, destination = ("inside", "outside") if truth.direction == "exit" else ("outside", "inside")
        source_seen = destination_seen = False
        timestamp = actor.start_ms
        while timestamp <= actor.end_ms + 1e-6:
            state = actor_state(actor, timestamp)
            if state is not None:
                position, heading = state
                body = articulated_body_points(position, height=actor.height, heading=heading, gait_phase=0.0)
                if timestamp <= truth.timestamp_ms and project_body(cameras[source], body, world.scene) is not None:
                    source_seen = True
                if timestamp >= truth.timestamp_ms and project_body(cameras[destination], body, world.scene) is not None:
                    destination_seen = True
            timestamp += 50.0
        result[str(truth.actor_id)] = bool(source_seen and destination_seen)
    return result


def _score(tape: Any, world: CrowdedWorld, passage_path: Path) -> dict[str, Any]:
    runtime = SceneCrossingRuntime(checkpoint_path=passage_path, run_id=world.world_id)
    snapshot = replay_runtime_tape(runtime, tape)
    events = settled_events_from_snapshot(snapshot, stream_id=world.world_id)
    truths = tuple(
        ScoringTruthEvent(world.world_id, world.pattern, row.actor_id, row.direction, float(row.timestamp_ms))
        for row in truth_for_crowded_world(world)
    )
    metrics = _score_settled_events(events, truth_events=truths, observable_event_keys=frozenset(), family_by_stream={world.world_id: world.pattern})
    pairs, matched_events, matched_truth = _match_events_to_truth(events, truths, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
    matched_actor_ids = sorted({truths[truth_index].actor_id for _event_index, truth_index in pairs})
    return {
        "events": list(snapshot.get("events") or ()),
        "tp": int(metrics["confusion"]["tp"]), "fp": int(metrics["confusion"]["fp"]), "fn": int(metrics["confusion"]["fn"]),
        "duplicates": int(metrics["duplicates"]), "wrong_direction": int(metrics["wrong_direction"]),
        "matched_actor_ids": matched_actor_ids,
        "extra_events": len(events) - len(matched_events),
    }


def _render_world(world: CrowdedWorld, *, fps: float, phase_seed: int, output_dir: Path, production: Any, passage_path: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    spec = rendered.build_owned_world_render_spec(
        output_dir=output_dir, actors=world.actors, fps=fps, width=WIDTH, height=HEIGHT,
        clip=CLIP, animation_phase_seed=phase_seed, post_world_tail_ms=3000.0,
    )
    blender = rendered.discover_blender()
    spec["renderer"] = {"blender_version": rendered._blender_version(blender), "worker_sha256": sha256_file(rendered.BLENDER_WORKER)}
    spec_path = output_dir / "render-spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    process = rendered._run_blender(blender, spec_path)
    manifest = json.loads((output_dir / "render-manifest.json").read_text(encoding="utf-8"))
    tape, perception = rendered._production_tape(output_dir=output_dir, manifest=manifest, production=production)
    rendered._write_tape(output_dir / "runtime-tape.json", tape)
    return {
        "spec_sha256": sha256_file(spec_path),
        "frame_set_sha256": rendered.rendered_frame_set_sha256(output_dir, manifest),
        "render_wall_seconds": float(process["wall_seconds"]),
        "source_frames": int(manifest["source_frames"]),
        "tape": tape,
        "perception": perception,
        "score": _score(tape, world, passage_path),
    }


def _technical_smoke() -> dict[str, Any]:
    _assert_qualified_route()
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    pair = _build_pairs(seed=TECHNICAL_SEED, count=1)[0]
    production, _detector, _pose, passage_path, _tracker = rendered._model_paths()
    if sha256_file(passage_path) != sha256_file(P065):
        raise RuntimeError("production Passage checkpoint is not P065")
    output = OUTPUT_ROOT / "technical-smoke-positive"
    if output.exists():
        import shutil
        shutil.rmtree(output)
    # Low resolution proves the multi-actor render/perception/scoring path only.
    global WIDTH, HEIGHT
    old = (WIDTH, HEIGHT)
    WIDTH, HEIGHT = 640, 360
    try:
        with exclusive_heavy_job(ROOT, action="rendered-tangential-close-technical-smoke"):
            row = _render_world(pair.positive, fps=15.0, phase_seed=TECHNICAL_SEED, output_dir=output, production=production, passage_path=passage_path)
    finally:
        WIDTH, HEIGHT = old
    payload = {
        "schema_version": 1, "kind": "rendered_tangential_close_fidelity_smoke", "date": "2026-11-04",
        "seed": TECHNICAL_SEED, "seed_disposition": "consumed_technical_only_do_not_reuse",
        "actor_count": len(pair.positive.actors), "truth_count": len(truth_for_crowded_world(pair.positive)),
        "physical_min_distance_m": pair.physical_min_distance_m,
        "source_frames": row["source_frames"], "render_wall_seconds": row["render_wall_seconds"],
        "helper_sha256": sha256_file(Path(__file__)), "p065_sha256": sha256_file(P065),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _freeze_payload() -> dict[str, Any]:
    qualified = _assert_qualified_route()
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    if smoke.get("seed") != TECHNICAL_SEED or smoke.get("helper_sha256") != helper_sha:
        raise RuntimeError("rendered close smoke does not bind current helper")
    return {
        "schema_version": 1, "kind": "rendered_tangential_close_fidelity_freeze", "date": "2026-11-04",
        "status": "frozen_before_fresh_scientific_render", "synthetic_only": True, "reviewed_real_used": False,
        "production_action": "none_P065_retained", "scientific_seed": SCIENTIFIC_SEED,
        "question": "Does the already-qualified full-resolution tangential edge-narrowing route survive two close ordinary exits while a matched shared-prefix turnback remains clean under production perception and P065?",
        "protocol": {
            "pairs": PAIR_COUNT, "source_fps": list(SOURCE_FPS), "resolution": [WIDTH, HEIGHT],
            "target_route": {
                "points": [list(row) for row in QUALIFIED_RGB_ROUTE],
                "actor_height_m": TARGET_HEIGHT_M,
                "source_pre_roll_ms": SOURCE_PRE_ROLL_MS,
                "speed_m_s": TARGET_SPEED_M_S,
                "tail_wait_ms": TAIL_WAIT_MS,
            },
            "target_delay_ms": list(TARGET_DELAY_MS),
            "first_to_target_ms": list(FIRST_TO_TARGET_MS), "second_to_target_ms": list(SECOND_TO_TARGET_MS),
            "ordinary_duration_ms": ORDINARY_DURATION_MS, "physical_clearance_m": PHYSICAL_CLEARANCE_M,
            "ordinary_placement_attempts_max": 32,
            "target_iou_min": TARGET_IOU_MIN, "baseline_offset_ms": BASELINE_OFFSET_MS, "mid_offset_ms": MID_OFFSET_MS,
        },
        "gate": GATE, "helper_sha256": helper_sha, "p065_sha256": sha256_file(P065),
        "qualified_rgb_receipt_sha256": sha256_file(QUALIFIED_RGB),
        "render_owner_sha256": sha256_file(ROOT / "pipeline/passage/training/rendered_observation.py"),
        "blender_worker_sha256": sha256_file(rendered.BLENDER_WORKER),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "provenance": {
            "single_actor_rgb": {
                "path": str(QUALIFIED_RGB.relative_to(ROOT)).replace("\\", "/"),
                "decision": qualified.get("decision"),
            },
            "rejected_procedural_close_composition": "pipeline/passage/benchmark/receipts/tangential-close-composition-census-v4-20261104.json",
            "control_diagnostic": "pipeline/passage/benchmark/receipts/tangential-close-composition-v4-control-failure-diagnostic-20261104.json",
        },
        "if_passes": "Authorizes one separately frozen varied rendered close-family census before any optimizer change. It does not authorize training or production.",
        "if_fails": "Close this rendered composition. Do not tune route geometry, close spacing, detector/tracker settings, or P065 on the consumed render.",
    }


def _run() -> dict[str, Any]:
    _assert_qualified_route()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol", "gate", "helper_sha256", "p065_sha256",
        "qualified_rgb_receipt_sha256", "render_owner_sha256",
        "blender_worker_sha256", "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"rendered tangential-close freeze mismatch: {key}")
    pairs = _build_pairs(seed=SCIENTIFIC_SEED, count=PAIR_COUNT)
    production, _detector, _pose, passage_path, _tracker = rendered._model_paths()
    if sha256_file(passage_path) != freeze["p065_sha256"]:
        raise RuntimeError("production Passage checkpoint changed after freeze")
    sources_before = source_bindings(scored_runtime_only=True)
    rows = []
    with exclusive_heavy_job(ROOT, action="rendered-tangential-close-fidelity"):
        for pair in pairs:
            pair_rows = {}
            for label, world in (("positive", pair.positive), ("control", pair.control)):
                output = OUTPUT_ROOT / f"scientific-{SCIENTIFIC_SEED}-pair-{pair.index:02d}-{label}"
                rendered_row = _render_world(world, fps=pair.fps, phase_seed=SCIENTIFIC_SEED + pair.index, output_dir=output, production=production, passage_path=passage_path)
                profile = _profile(rendered_row["tape"], world, pair.target_actor_id, pair.target_truth_ms, pair.branch_ms)
                support = _physical_support(world)
                pair_rows[label] = {
                    "frame_set_sha256": rendered_row["frame_set_sha256"], "render_wall_seconds": rendered_row["render_wall_seconds"],
                    "source_frames": rendered_row["source_frames"], "profile": profile, "physical_support": support,
                    "score": rendered_row["score"],
                }
            pos = pair_rows["positive"]
            ctl = pair_rows["control"]
            pos_matched = set(pos["score"]["matched_actor_ids"])
            ctl_matched = set(ctl["score"]["matched_actor_ids"])
            checks = {
                "positive_truth_count": len(truth_for_crowded_world(pair.positive)) == GATE["positive_truth_count"],
                "control_truth_count": len(truth_for_crowded_world(pair.control)) == GATE["control_truth_count"],
                "physical_clearance": pair.physical_min_distance_m >= GATE["physical_clearance_min_m"],
                "positive_all_truth_physically_supported": all(pos["physical_support"].values()),
                "control_all_truth_physically_supported": all(ctl["physical_support"].values()),
                "positive_target_source_profile": bool(pos["profile"]["narrowing"]),
                "control_target_source_profile": bool(ctl["profile"]["narrowing"]),
                "positive_target_destination_track": bool(pos["profile"]["destination_rows"]),
                "positive_target_missed": pair.target_actor_id not in pos_matched,
                "positive_ordinary_both_matched": set(pair.ordinary_actor_ids).issubset(pos_matched),
                "positive_no_extra": int(pos["score"]["extra_events"]) <= GATE["positive_extra_events_max"],
                "control_ordinary_both_matched": set(pair.ordinary_actor_ids).issubset(ctl_matched),
                "control_no_extra": int(ctl["score"]["extra_events"]) <= GATE["control_extra_events_max"],
            }
            rows.append({
                "pair_index": pair.index, "fps": pair.fps, "physical_min_distance_m": pair.physical_min_distance_m,
                "target_truth_ms": pair.target_truth_ms, "branch_ms": pair.branch_ms,
                "checks": checks, "pass": all(checks.values()), **pair_rows,
            })
    if source_bindings(scored_runtime_only=True) != sources_before:
        raise RuntimeError("scored sources changed during rendered tangential-close run")
    gate = {"pass": len(rows) == PAIR_COUNT and all(row["pass"] for row in rows), "pairs_passed": sum(row["pass"] for row in rows)}
    payload = {
        "schema_version": 1, "kind": "rendered_tangential_close_fidelity", "date": "2026-11-04",
        "decision": "rendered_tangential_close_fidelity_pass" if gate["pass"] else "rendered_tangential_close_fidelity_fail",
        "seed": SCIENTIFIC_SEED, "seed_disposition": "consumed_scientific_do_not_reuse", "synthetic_only": True,
        "reviewed_real_used": False, "production_action": "none_P065_retained", "gate": gate, "pairs": rows,
        "helper_sha256": sha256_file(Path(__file__)), "p065_sha256": sha256_file(P065),
        "policy": "Synthetic actor identity is used only offline to match rendered target observations to owned physical projection. It never enters detector, tracker, Passage inputs, or event decoding.",
    }
    RESULT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True)); return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True)); return
    result = _run()
    print(json.dumps({"decision": result["decision"], "gate": result["gate"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
