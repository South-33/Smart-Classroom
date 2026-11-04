"""Offline camera-RGB to production-observation Passage pilot.

The route is synthetic. Blender produces RGB only. The SmartCampus host then
runs the configured frozen detector, production TrackTrack, pose model/matcher
and installed Passage runtime. Physical truth stays separate from RuntimeTape.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Mapping, Sequence

import cv2

from pipeline.detection.prepare import detector_to_original_xyxy, prepare_detector_frame_for_shape
from pipeline.passage.scene_crossing import DECISION_DELAY_MS, SAMPLE_PERIOD_MS, SceneCrossingRuntime
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.physical_worlds import Scene
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape, TrackBoundary
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.worlds import Actor, actor_state
from pipeline.runtime.backends import create_person_tracker
from pipeline.runtime.config import load_production_config, preferred_runtime_artifact


ROOT = Path(__file__).resolve().parents[3]
SCENE_DIR = ROOT / "pipeline/passage/training/scenes/classroom"
SCENE_GLb = SCENE_DIR / "classroom.glb"
SCENE_JSON = SCENE_DIR / "scene.json"
MOTION_GLb = ROOT / "pipeline/passage/training/assets/human-motion/locomotion.glb"
BLENDER_WORKER = Path(__file__).with_name("rendered_observation_blender.py")
DEFAULT_OUTPUT_ROOT = ROOT / "pipeline/passage/training/output/rendered-observation"
MIN_POST_CROSSING_DECISION_MS = DECISION_DELAY_MS + SAMPLE_PERIOD_MS
DEFAULT_RENDER_WIDTH = 1920
DEFAULT_RENDER_HEIGHT = 1080
FAST_RENDER_WIDTH = 640
FAST_RENDER_HEIGHT = 360
# The supplied doorway photo shows open air above a balcony parapet, while the
# recovered GLB carries a full-height opposite hall wall. Height and exterior
# photometry are not measured; keep the correction explicit in each render
# specification so it cannot be mistaken for calibrated geometry.
HALL_PARAPET_HEIGHT_ASSUMPTION_M = 1.05
EXTERIOR_BACKDROP_COLOR_ASSUMPTION = (0.68, 0.74, 0.82)


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _binding_digest(binding: Mapping[str, str]) -> str:
    payload = json.dumps(dict(binding), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def discover_blender(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("BLENDER_EXE")
    if env:
        candidates.append(Path(env).expanduser())
    on_path = shutil.which("blender")
    if on_path:
        candidates.append(Path(on_path))
    candidates.extend(
        sorted(
            (ROOT / ".codex/tools").glob("blender-*/blender.exe"),
            reverse=True,
        )
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        "Blender was not found. Pass --blender, set BLENDER_EXE, put blender on PATH, "
        "or keep a portable build under .codex/tools/blender-*/blender.exe."
    )


def _scene_camera_origins() -> tuple[tuple[str, tuple[float, float, float]], ...]:
    payload = json.loads(SCENE_JSON.read_text(encoding="utf-8"))
    cameras = payload.get("cameras") or {}
    return tuple(
        (str(role), tuple(float(value) for value in row["origin_m"]))
        for role, row in sorted(cameras.items())
    )


def active_camera_payload() -> dict[str, dict[str, Any]]:
    scene = Scene(camera_origins=_scene_camera_origins())
    cameras = recording_constrained_cameras(scene=scene)
    return {
        role: {
            "slot_id": str(camera.slot_id),
            "origin": [float(value) for value in camera.origin],
            "forward": [float(value) for value in camera.forward],
            "hfov_deg": float(camera.hfov_deg),
            "hfov_source": str(camera.hfov_source),
        }
        for role, camera in sorted(cameras.items())
    }


def route_start_y(direction: str) -> float:
    if direction == "entry":
        return -1.35
    if direction == "exit":
        return 1.35
    raise ValueError("direction must be entry or exit")


def sampled_actor_trajectory(
    actor: Actor,
    *,
    fps: float,
    post_actor_tail_ms: float = MIN_POST_CROSSING_DECISION_MS,
) -> dict[str, Any]:
    """Sample one owned synthetic actor path for offline RGB rendering.

    ``actor_state`` remains the physical path owner. The extra tail extends only
    the camera clock so a delayed Passage decision can still be observed after
    the crossing. The actor is absent after its owned lifetime instead of being
    frozen visibly at its final state.
    """
    lifetime_ms = float(actor.end_ms) - float(actor.start_ms)
    if lifetime_ms <= 0.0:
        raise ValueError("rendered actor trajectory requires positive lifetime")
    duration_ms = lifetime_ms + float(post_actor_tail_ms)
    intervals = int(math.ceil(duration_ms * float(fps) / 1000.0 - 1e-12))
    duration_seconds = intervals / float(fps)
    return sampled_actor_trajectory_on_clock(
        actor,
        fps=fps,
        duration_seconds=duration_seconds,
        clock_start_ms=float(actor.start_ms),
        post_actor_tail_ms=post_actor_tail_ms,
    )


def sampled_actor_trajectory_on_clock(
    actor: Actor,
    *,
    fps: float,
    duration_seconds: float,
    clock_start_ms: float = 0.0,
    post_actor_tail_ms: float = 0.0,
) -> dict[str, Any]:
    """Sample one owned actor on a shared render clock.

    The actor is hidden before ``start_ms`` and after ``end_ms``. Physical
    position and heading still come only from ``actor_state``. This lets a
    multi-person render preserve one world clock without shifting any actor's
    owned trajectory.
    """
    if not math.isfinite(fps) or fps < 5.0 or fps > 60.0:
        raise ValueError("fps must be finite and in [5, 60]")
    if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
        raise ValueError("duration must be finite and positive")
    if not math.isfinite(clock_start_ms):
        raise ValueError("clock_start_ms must be finite")
    if not math.isfinite(post_actor_tail_ms) or post_actor_tail_ms < 0.0:
        raise ValueError("post_actor_tail_ms must be finite and non-negative")
    lifetime_ms = float(actor.end_ms) - float(actor.start_ms)
    if lifetime_ms <= 0.0:
        raise ValueError("rendered actor trajectory requires positive lifetime")
    final_state = actor_state(actor, float(actor.end_ms))
    if final_state is None:
        raise ValueError("actor_state must exist at actor.end_ms")

    start_state = actor_state(actor, float(actor.start_ms))
    if start_state is None:
        raise ValueError("actor_state must exist at actor.start_ms")

    initial_heading = tuple(float(value) for value in start_state[1])
    if math.hypot(*initial_heading) <= 1e-9 and str(actor.scenario) == "goal_walk":
        # A goal-walk can begin with a stationary hold.  Seeding that zero
        # heading from the final state leaks branch-specific tail direction
        # into frames that precede the branch.  Use the first real owned
        # movement instead so matched prefixes remain visually matched.
        if actor.floor_headings:
            for heading in actor.floor_headings:
                candidate = (float(heading[0]), float(heading[1]))
                if math.hypot(*candidate) > 1e-9:
                    initial_heading = candidate
                    break
        if math.hypot(*initial_heading) <= 1e-9:
            for before, after in zip(actor.floor_trajectory, actor.floor_trajectory[1:]):
                candidate = (
                    float(after[1]) - float(before[1]),
                    float(after[2]) - float(before[2]),
                )
                if math.hypot(*candidate) > 1e-9:
                    initial_heading = candidate
                    break
    if math.hypot(*initial_heading) <= 1e-9:
        initial_heading = tuple(float(value) for value in final_state[1])
    intervals = int(round(float(duration_seconds) * float(fps)))
    samples: list[dict[str, Any]] = []
    previous_heading = initial_heading
    previous_position: tuple[float, float, float] | None = None
    path_distance_m = 0.0
    for source_frame in range(intervals + 1):
        relative_ms = source_frame / float(fps) * 1000.0
        world_ms = float(clock_start_ms) + relative_ms
        actor_ms = min(float(actor.end_ms), max(float(actor.start_ms), world_ms))
        state = actor_state(actor, actor_ms)
        if state is None:
            raise RuntimeError(f"actor_state missing inside owned lifetime at {actor_ms:.3f} ms")
        position, heading = state
        position_xyz = tuple(float(value) for value in position)
        heading_xy = (float(heading[0]), float(heading[1]))
        if math.hypot(*heading_xy) <= 1e-9:
            heading_xy = previous_heading
        else:
            previous_heading = heading_xy
        actor_present = float(actor.start_ms) - 1e-9 <= world_ms <= float(actor.end_ms) + 1e-9
        if actor_present:
            if previous_position is not None:
                path_distance_m += math.hypot(
                    position_xyz[0] - previous_position[0],
                    position_xyz[1] - previous_position[1],
                )
            previous_position = position_xyz
        else:
            previous_position = None
        samples.append(
            {
                "source_frame": source_frame,
                "timestamp_ms": round(relative_ms, 6),
                "world_timestamp_ms": round(world_ms, 6),
                "actor_timestamp_ms": round(actor_ms, 6),
                "position_m": [round(value, 8) for value in position_xyz],
                "heading_xy": [round(float(value), 8) for value in heading_xy],
                "held_after_actor_end": world_ms > float(actor.end_ms) + 1e-9,
                "actor_present": actor_present,
                "path_distance_m": round(path_distance_m, 8),
            }
        )
    return {
        "source": "pipeline.passage.training.worlds.actor_state",
        "world_actor_id": str(actor.actor_id),
        "scenario": str(actor.scenario),
        "actor_start_ms": round(float(actor.start_ms), 6),
        "actor_end_ms": round(float(actor.end_ms), 6),
        "post_actor_tail_ms": round(float(post_actor_tail_ms), 6),
        "clock_start_ms": round(float(clock_start_ms), 6),
        "animation_phase_source": "path_distance_m",
        "duration_seconds": float(duration_seconds),
        "samples": samples,
    }


def _validated_trajectory(
    trajectory: Mapping[str, Any],
    *,
    fps: float,
    duration_seconds: float,
) -> dict[str, Any]:
    payload = dict(trajectory)
    samples = [dict(row) for row in payload.get("samples") or ()]
    expected = int(round(float(duration_seconds) * float(fps))) + 1
    if len(samples) != expected:
        raise ValueError(
            f"render trajectory must contain {expected} samples for duration/fps; got {len(samples)}"
        )
    has_path_distance = any("path_distance_m" in row for row in samples)
    previous_path_distance = -float("inf")
    for index, row in enumerate(samples):
        if int(row.get("source_frame", -1)) != index:
            raise ValueError("render trajectory source_frame values must be contiguous from zero")
        expected_ms = index / float(fps) * 1000.0
        if abs(float(row.get("timestamp_ms", math.nan)) - expected_ms) > 1e-3:
            raise ValueError("render trajectory timestamps must follow the render source clock")
        position = tuple(float(value) for value in row.get("position_m") or ())
        heading = tuple(float(value) for value in row.get("heading_xy") or ())
        if len(position) != 3 or not all(math.isfinite(value) for value in position):
            raise ValueError("render trajectory position_m must contain three finite values")
        if (
            len(heading) != 2
            or not all(math.isfinite(value) for value in heading)
            or math.hypot(*heading) <= 1e-9
        ):
            raise ValueError("render trajectory heading_xy must contain a non-zero finite direction")
        if not isinstance(row.get("actor_present", True), bool):
            raise ValueError("render trajectory actor_present must be boolean")
        if has_path_distance:
            if "path_distance_m" not in row:
                raise ValueError(
                    "render trajectory path_distance_m must be present on every sample"
                )
            path_distance = float(row["path_distance_m"])
            if not math.isfinite(path_distance) or path_distance < 0.0:
                raise ValueError(
                    "render trajectory path_distance_m must be finite and non-negative"
                )
            if path_distance + 1e-8 < previous_path_distance:
                raise ValueError(
                    "render trajectory path_distance_m must be monotone"
                )
            previous_path_distance = path_distance
    payload["samples"] = samples
    return payload


def build_render_spec(
    *,
    output_dir: Path,
    direction: str,
    fps: float,
    duration_seconds: float,
    width: int,
    height: int,
    route_x_m: float,
    clip: str,
    animation_glb: Path | None = None,
    actor_height_m: float | None = None,
    trajectory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if direction not in {"entry", "exit"}:
        raise ValueError("direction must be entry or exit")
    if not math.isfinite(fps) or fps < 5.0 or fps > 60.0:
        raise ValueError("fps must be finite and in [5, 60]")
    if not math.isfinite(duration_seconds) or not 1.0 <= duration_seconds <= 30.0:
        raise ValueError("duration must be finite and in [1, 30] seconds")
    if width < 320 or height < 240 or width > 3840 or height > 2160:
        raise ValueError("render size must be between 320x240 and 3840x2160")
    if not math.isfinite(route_x_m):
        raise ValueError("route x must be finite")
    if actor_height_m is not None and (
        not math.isfinite(actor_height_m) or not 0.5 <= actor_height_m <= 3.0
    ):
        raise ValueError("actor height must be finite and in [0.5, 3.0] metres")
    selected_animation = (animation_glb or MOTION_GLb).resolve()
    if not selected_animation.is_file():
        raise FileNotFoundError(selected_animation)
    spec = {
        "schema_version": 1,
        "scene_glb": str(SCENE_GLb.resolve()),
        "animation_glb": str(selected_animation),
        "output_dir": str(output_dir.resolve()),
        "direction": direction,
        "clip": str(clip),
        "clip_fps": 24.0,
        "fps": float(fps),
        "duration_seconds": float(duration_seconds),
        "width": int(width),
        "height": int(height),
        "route_x_m": float(route_x_m),
        "start_y_m": route_start_y(direction),
        "render_environment": {
            "hall_opposite_wall": "photo_parapet_assumption",
            "hall_parapet_height_m": HALL_PARAPET_HEIGHT_ASSUMPTION_M,
            "exterior_backdrop_rgb": list(EXTERIOR_BACKDROP_COLOR_ASSUMPTION),
            "source": (
                "supplied doorway photo; parapet height and exterior photometry "
                "are qualitative, not measured calibration"
            ),
        },
        "cameras": active_camera_payload(),
    }
    if actor_height_m is not None:
        spec["actor_height_m"] = float(actor_height_m)
    if trajectory is not None:
        spec["trajectory"] = _validated_trajectory(
            trajectory,
            fps=fps,
            duration_seconds=duration_seconds,
        )
    return spec


def build_owned_actor_render_spec(
    *,
    output_dir: Path,
    actor: Actor,
    direction: str,
    fps: float,
    width: int,
    height: int,
    clip: str,
    animation_glb: Path | None = None,
    post_actor_tail_ms: float = MIN_POST_CROSSING_DECISION_MS,
) -> dict[str, Any]:
    """Bind one physical actor to the render inputs that can change perception."""
    trajectory = sampled_actor_trajectory(
        actor,
        fps=fps,
        post_actor_tail_ms=post_actor_tail_ms,
    )
    return build_render_spec(
        output_dir=output_dir,
        direction=direction,
        fps=fps,
        duration_seconds=float(trajectory["duration_seconds"]),
        width=width,
        height=height,
        route_x_m=float(actor.x),
        clip=clip,
        animation_glb=animation_glb,
        actor_height_m=float(actor.height),
        trajectory=trajectory,
    )


def build_owned_world_render_spec(
    *,
    output_dir: Path,
    actors: Sequence[Actor],
    fps: float,
    width: int,
    height: int,
    clip: str,
    animation_phase_seed: int,
    animation_glb: Path | None = None,
    post_world_tail_ms: float = MIN_POST_CROSSING_DECISION_MS,
) -> dict[str, Any]:
    """Bind several owned actors to one shared rendered source clock.

    This is an offline observation diagnostic only. The physical actor paths
    remain owned by ``actor_state``; rendering changes appearance, occlusion and
    production perception, not the synthetic world truth.
    """
    actor_rows = tuple(actors)
    if not actor_rows:
        raise ValueError("multi-actor render requires at least one actor")
    if len(actor_rows) > 30:
        raise ValueError("multi-actor render supports at most 30 actors")
    actor_ids = [str(actor.actor_id) for actor in actor_rows]
    if len(set(actor_ids)) != len(actor_ids):
        raise ValueError("multi-actor render requires unique actor IDs")
    if not math.isfinite(fps) or fps < 5.0 or fps > 60.0:
        raise ValueError("fps must be finite and in [5, 60]")
    if width < 320 or height < 240 or width > 3840 or height > 2160:
        raise ValueError("render size must be between 320x240 and 3840x2160")
    if not math.isfinite(post_world_tail_ms) or post_world_tail_ms < 0.0:
        raise ValueError("post_world_tail_ms must be finite and non-negative")
    if not isinstance(animation_phase_seed, int) or isinstance(animation_phase_seed, bool):
        raise ValueError("animation_phase_seed must be an integer")
    selected_animation = (animation_glb or MOTION_GLb).resolve()
    if not selected_animation.is_file():
        raise FileNotFoundError(selected_animation)
    world_end_ms = max(float(actor.end_ms) for actor in actor_rows)
    duration_ms = world_end_ms + float(post_world_tail_ms)
    intervals = int(math.ceil(duration_ms * float(fps) / 1000.0 - 1e-12))
    duration_seconds = intervals / float(fps)
    if not 1.0 <= duration_seconds <= 60.0:
        raise ValueError("multi-actor render duration must be in [1, 60] seconds")

    phase_namespace = hashlib.sha256(
        f"rendered-observation-phase-v1:{animation_phase_seed}".encode("utf-8")
    ).digest()
    rendered_actors = []
    for actor_index, actor in enumerate(actor_rows):
        phase_digest = hashlib.sha256(
            phase_namespace + actor_index.to_bytes(4, "big", signed=False)
        ).digest()
        phase_offset_fraction = int.from_bytes(phase_digest[:8], "big") / float(1 << 64)
        trajectory = sampled_actor_trajectory_on_clock(
            actor,
            fps=fps,
            duration_seconds=duration_seconds,
            clock_start_ms=0.0,
            post_actor_tail_ms=max(0.0, duration_ms - float(actor.end_ms)),
        )
        rendered_actors.append(
            {
                "actor_id": str(actor.actor_id),
                "scenario": str(actor.scenario),
                "animation_glb": str(selected_animation),
                "clip": str(clip),
                "clip_fps": 24.0,
                # Rendering-only nuisance variation prevents a busy scene from
                # freezing every stationary actor at the same walk pose.  The
                # world-owned seed is a separate hash stream, so actor identity
                # and scorer labels never enter the rendered phase.
                "animation_phase_offset_fraction": phase_offset_fraction,
                "route_x_m": float(actor.x),
                "start_y_m": float(trajectory["samples"][0]["position_m"][1]),
                "actor_height_m": float(actor.height),
                "trajectory": _validated_trajectory(
                    trajectory,
                    fps=fps,
                    duration_seconds=duration_seconds,
                ),
            }
        )

    return {
        "schema_version": 2,
        "scene_glb": str(SCENE_GLb.resolve()),
        "output_dir": str(output_dir.resolve()),
        "direction": "mixed",
        "animation_phase_seed": int(animation_phase_seed),
        "fps": float(fps),
        "duration_seconds": duration_seconds,
        "width": int(width),
        "height": int(height),
        "render_environment": {
            "hall_opposite_wall": "photo_parapet_assumption",
            "hall_parapet_height_m": HALL_PARAPET_HEIGHT_ASSUMPTION_M,
            "exterior_backdrop_rgb": list(EXTERIOR_BACKDROP_COLOR_ASSUMPTION),
            "source": (
                "supplied doorway photo; parapet height and exterior photometry "
                "are qualitative, not measured calibration"
            ),
        },
        "cameras": active_camera_payload(),
        "actors": rendered_actors,
    }


def slice_owned_world_render_spec(
    spec: Mapping[str, Any],
    *,
    output_dir: Path,
    world_start_ms: float,
    world_end_ms: float,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    """Create an exact source-clock window from one schema-v2 world render spec.

    Path distance, physical world timestamps, actor lifetime and seeded animation
    phase are preserved. Only the local render frame/timestamp indices are
    rebased. This is for observer-fidelity slices; it does not create new truth.
    """
    if int(spec.get("schema_version", -1)) != 2 or not spec.get("actors"):
        raise ValueError("world render slicing requires a schema-v2 multi-actor spec")
    fps = float(spec["fps"])
    duration_seconds = float(spec["duration_seconds"])
    if not math.isfinite(world_start_ms) or not math.isfinite(world_end_ms):
        raise ValueError("world render window bounds must be finite")
    if world_start_ms < 0.0 or world_end_ms <= world_start_ms:
        raise ValueError("world render window requires 0 <= start < end")
    max_ms = duration_seconds * 1000.0
    if world_end_ms > max_ms + 1e-6:
        raise ValueError(f"world render window ends after source spec: {world_end_ms} > {max_ms}")
    target_width = int(spec["width"] if width is None else width)
    target_height = int(spec["height"] if height is None else height)
    if target_width < 320 or target_height < 240 or target_width > 3840 or target_height > 2160:
        raise ValueError("render size must be between 320x240 and 3840x2160")

    first_frame = int(math.floor(world_start_ms * fps / 1000.0 + 1e-12))
    last_frame = int(math.ceil(world_end_ms * fps / 1000.0 - 1e-12))
    source_frames = int(round(duration_seconds * fps)) + 1
    first_frame = max(0, min(first_frame, source_frames - 2))
    last_frame = max(first_frame + 1, min(last_frame, source_frames - 1))
    window_frames = last_frame - first_frame + 1
    snapped_start_ms = first_frame / fps * 1000.0
    snapped_end_ms = last_frame / fps * 1000.0

    sliced = copy.deepcopy(dict(spec))
    sliced["output_dir"] = str(output_dir.resolve())
    sliced["width"] = target_width
    sliced["height"] = target_height
    sliced["duration_seconds"] = (window_frames - 1) / fps
    sliced["diagnostic_window"] = {
        "purpose": "observer_fidelity_window_only",
        "requested_world_start_ms": float(world_start_ms),
        "requested_world_end_ms": float(world_end_ms),
        "world_source_frame_first": first_frame,
        "world_source_frame_last": last_frame,
        "world_clock_start_ms": round(snapped_start_ms, 6),
        "world_clock_end_ms": round(snapped_end_ms, 6),
    }
    for actor in sliced["actors"]:
        trajectory = actor["trajectory"]
        source_samples = list(trajectory.get("samples") or ())
        if len(source_samples) != source_frames:
            raise ValueError("source world actor trajectory length does not match source spec")
        samples = copy.deepcopy(source_samples[first_frame : last_frame + 1])
        for local_frame, row in enumerate(samples):
            row["world_source_frame"] = first_frame + local_frame
            row["source_frame"] = local_frame
            row["timestamp_ms"] = round(local_frame / fps * 1000.0, 6)
        trajectory["samples"] = samples
        trajectory["clock_start_ms"] = round(snapped_start_ms, 6)
        trajectory["duration_seconds"] = sliced["duration_seconds"]
        actor["start_y_m"] = float(samples[0]["position_m"][1])
        _validated_trajectory(
            trajectory,
            fps=fps,
            duration_seconds=sliced["duration_seconds"],
        )
    return sliced


def physical_crossing(manifest: Mapping[str, Any], direction: str) -> dict[str, Any]:
    samples = list(manifest.get("samples") or ())
    expected_sign = 1.0 if direction == "entry" else -1.0
    for before, after in zip(samples, samples[1:]):
        first_y = float(before["root_m"][1])
        second_y = float(after["root_m"][1])
        if (first_y * expected_sign) <= 0.0 < (second_y * expected_sign):
            span = second_y - first_y
            if abs(span) <= 1e-12:
                continue
            fraction = -first_y / span
            timestamp_ms = float(before["timestamp_ms"]) + fraction * (
                float(after["timestamp_ms"]) - float(before["timestamp_ms"])
            )
            return {
                "direction": direction,
                "timestamp_ms": round(timestamp_ms, 6),
                "before_frame": int(before["source_frame"]),
                "after_frame": int(after["source_frame"]),
            }
    raise RuntimeError("rendered route did not cross the classroom partition")


def passage_evaluation_coverage(
    manifest: Mapping[str, Any],
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """State whether the rendered tail can contain a delayed Passage decision.

    A short geometry probe is still useful for camera/perception inspection, but
    absence of an event is not evidence of a model miss when the clip ends before
    the fixed decoder delay can elapse. One model sample is added for phase
    quantization at the end of the rendered sequence.
    """
    post_crossing_ms = max(
        0.0,
        float(manifest["duration_seconds"]) * 1000.0
        - float(truth["timestamp_ms"]),
    )
    return {
        "post_crossing_ms": round(post_crossing_ms, 6),
        "minimum_post_crossing_ms": round(MIN_POST_CROSSING_DECISION_MS, 6),
        "decision_tail_complete": (
            post_crossing_ms >= MIN_POST_CROSSING_DECISION_MS - 1e-9
        ),
    }


def perception_handoff_summary(
    perception: Mapping[str, Any],
    truth: Mapping[str, Any],
    *,
    fps: float,
) -> dict[str, Any]:
    """Summarize the camera-local handoff produced by the perception stack."""
    direction = str(truth["direction"])
    source_role, destination_role = (
        ("outside", "inside") if direction == "entry" else ("inside", "outside")
    )
    roles = perception.get("roles") or {}
    source = roles.get(source_role) or {}
    destination = roles.get(destination_role) or {}
    frame_ms = 1000.0 / float(fps)
    crossing_ms = float(truth["timestamp_ms"])

    def frame_time(frames: Any, *, first: bool) -> float | None:
        values = [int(value) for value in (frames or ())]
        if not values:
            return None
        frame_index = min(values) if first else max(values)
        return float(frame_index) * frame_ms

    source_last_track_ms = frame_time(source.get("tracked_frames"), first=False)
    destination_first_track_ms = frame_time(destination.get("tracked_frames"), first=True)
    source_last_detection_ms = frame_time(source.get("detected_frames"), first=False)
    destination_first_detection_ms = frame_time(destination.get("detected_frames"), first=True)

    def gap(first_ms: float | None, second_ms: float | None) -> float | None:
        if first_ms is None or second_ms is None:
            return None
        return round(second_ms - first_ms, 3)

    def relative(value_ms: float | None) -> float | None:
        if value_ms is None:
            return None
        return round(value_ms - crossing_ms, 3)

    return {
        "source_role": source_role,
        "destination_role": destination_role,
        "source_last_track_ms": None if source_last_track_ms is None else round(source_last_track_ms, 3),
        "destination_first_track_ms": (
            None if destination_first_track_ms is None else round(destination_first_track_ms, 3)
        ),
        "track_gap_ms": gap(source_last_track_ms, destination_first_track_ms),
        "source_last_track_from_crossing_ms": relative(source_last_track_ms),
        "destination_first_track_from_crossing_ms": relative(destination_first_track_ms),
        "source_last_detection_ms": (
            None if source_last_detection_ms is None else round(source_last_detection_ms, 3)
        ),
        "destination_first_detection_ms": (
            None if destination_first_detection_ms is None else round(destination_first_detection_ms, 3)
        ),
        "detection_gap_ms": gap(source_last_detection_ms, destination_first_detection_ms),
        "destination_track_formed": destination_first_track_ms is not None,
    }


def perception_endpoint_summary(
    tape: RuntimeTape,
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe the source-loss and destination-birth observations for one route.

    The current render command contains one synthetic actor, so the last source
    observation and first destination observation are unambiguous diagnostics.
    Keep this separate from RuntimeTape itself: these measurements are for
    observation-fidelity work and never become Passage inputs.
    """
    direction = str(truth["direction"])
    source_role, destination_role = (
        ("outside", "inside") if direction == "entry" else ("inside", "outside")
    )
    crossing_ms = float(truth["timestamp_ms"])
    rows = list(tape.observations)

    def endpoint(role: str, *, first: bool) -> dict[str, Any] | None:
        candidates = [
            row for row in rows
            if str(row.get("camera_role")) == role
        ]
        if not candidates:
            return None
        row = (min if first else max)(
            candidates,
            key=lambda value: float(value["timestamp_ms"]),
        )
        bbox = [float(value) for value in row["bbox"]]
        width, height = [float(value) for value in row["frame_size"]]
        box_width = max(0.0, bbox[2] - bbox[0])
        box_height = max(0.0, bbox[3] - bbox[1])
        pose = row.get("pose_keypoints") or ()
        confident_pose = sum(
            1
            for point in pose[:17]
            if isinstance(point, Sequence)
            and len(point) >= 3
            and math.isfinite(float(point[2]))
            and float(point[2]) >= 0.25
        )
        return {
            "timestamp_ms": round(float(row["timestamp_ms"]), 3),
            "from_crossing_ms": round(
                float(row["timestamp_ms"]) - crossing_ms,
                3,
            ),
            "frame_index": int(row["frame_index"]),
            "local_track_id": int(row["local_track_id"]),
            "bbox_px": [int(round(value)) for value in bbox],
            "bbox_width_fraction": round(box_width / max(width, 1.0), 6),
            "bbox_height_fraction": round(box_height / max(height, 1.0), 6),
            "bbox_center_x_fraction": round(
                (bbox[0] + bbox[2]) * 0.5 / max(width, 1.0),
                6,
            ),
            "bbox_center_y_fraction": round(
                (bbox[1] + bbox[3]) * 0.5 / max(height, 1.0),
                6,
            ),
            "detection_confidence": round(
                float(row["detection_confidence"]),
                6,
            ),
            "pose_keypoints_at_025": int(confident_pose),
            "clipped_edges": {
                "left": bbox[0] <= 1.0,
                "top": bbox[1] <= 1.0,
                "right": bbox[2] >= width - 1.0,
                "bottom": bbox[3] >= height - 1.0,
            },
        }

    return {
        "source_role": source_role,
        "destination_role": destination_role,
        "source_last": endpoint(source_role, first=False),
        "destination_first": endpoint(destination_role, first=True),
    }


def perception_source_edge_timeline(
    tape: RuntimeTape,
    perception: Mapping[str, Any],
    truth: Mapping[str, Any],
    *,
    lookback_ms: float = 1500.0,
    lookahead_ms: float = 300.0,
) -> dict[str, Any]:
    """Expose detector candidates and TrackTrack ownership near source loss.

    This is observation-fidelity evidence only. It never modifies the runtime
    tape or the inputs consumed by Passage. Keeping detector candidates separate
    from tracker output makes candidate-set mismatch visible instead of
    collapsing it into one endpoint box.
    """
    if (
        not math.isfinite(lookback_ms)
        or not math.isfinite(lookahead_ms)
        or lookback_ms < 0.0
        or lookahead_ms < 0.0
    ):
        raise ValueError("timeline lookback/lookahead must be finite and non-negative")
    direction = str(truth["direction"])
    source_role = "outside" if direction == "entry" else "inside"
    crossing_ms = float(truth["timestamp_ms"])
    lower_ms = crossing_ms - float(lookback_ms)
    upper_ms = crossing_ms + float(lookahead_ms)

    source_stats = ((perception.get("roles") or {}).get(source_role) or {})
    detector_by_frame = {
        int(row["frame_index"]): row
        for row in (source_stats.get("raw_detector_timeline") or ())
        if lower_ms - 1e-9 <= float(row["timestamp_ms"]) <= upper_ms + 1e-9
    }
    lifecycle_by_frame = {
        int(row["frame_index"]): row
        for row in (source_stats.get("tracker_lifecycle_timeline") or ())
        if lower_ms - 1e-9 <= float(row["timestamp_ms"]) <= upper_ms + 1e-9
    }
    tracks_by_frame: dict[int, list[dict[str, Any]]] = {}
    for row in tape.observations:
        if str(row.get("camera_role")) != source_role:
            continue
        timestamp_ms = float(row["timestamp_ms"])
        if not lower_ms - 1e-9 <= timestamp_ms <= upper_ms + 1e-9:
            continue
        bbox = [float(value) for value in row["bbox"]]
        width, height = [float(value) for value in row["frame_size"]]
        tracks_by_frame.setdefault(int(row["frame_index"]), []).append(
            {
                "local_track_id": int(row["local_track_id"]),
                "bbox_px": [int(round(value)) for value in bbox],
                "bbox_width_fraction": round(
                    max(0.0, bbox[2] - bbox[0]) / max(width, 1.0),
                    6,
                ),
                "bbox_height_fraction": round(
                    max(0.0, bbox[3] - bbox[1]) / max(height, 1.0),
                    6,
                ),
                "detection_confidence": round(
                    float(row["detection_confidence"]),
                    6,
                ),
                "association": dict(row.get("association") or {}),
            }
        )

    frames = []
    for sample in tape.camera_samples:
        if str(sample.camera_role) != source_role:
            continue
        timestamp_ms = float(sample.timestamp_ms)
        if not lower_ms - 1e-9 <= timestamp_ms <= upper_ms + 1e-9:
            continue
        frame_index = int(sample.frame_index)
        detector = detector_by_frame.get(frame_index)
        lifecycle = lifecycle_by_frame.get(frame_index)
        frames.append(
            {
                "frame_index": frame_index,
                "timestamp_ms": round(timestamp_ms, 3),
                "from_crossing_ms": round(timestamp_ms - crossing_ms, 3),
                "candidates": (
                    list(detector.get("candidates") or ())
                    if detector is not None
                    else []
                ),
                "tracks": sorted(
                    tracks_by_frame.get(frame_index, ()),
                    key=lambda value: int(value["local_track_id"]),
                ),
                "active_track_ids": (
                    list(lifecycle.get("active_track_ids") or ())
                    if lifecycle is not None
                    else []
                ),
                "lost_track_ids": (
                    list(lifecycle.get("lost_track_ids") or ())
                    if lifecycle is not None
                    else []
                ),
            }
        )
    return {
        "source_role": source_role,
        "crossing_ms": round(crossing_ms, 3),
        "lookback_ms": float(lookback_ms),
        "lookahead_ms": float(lookahead_ms),
        "frames": frames,
    }


def _blender_version(blender: Path) -> str:
    result = subprocess.run(
        [str(blender), "--version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return " | ".join(line.strip() for line in result.stdout.splitlines()[:2] if line.strip())


def _run_blender(blender: Path, spec_path: Path) -> dict[str, Any]:
    """Run Blender with bounded logs and best-effort process-tree telemetry."""
    command = [
        str(blender),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(BLENDER_WORKER),
        "--",
        "--spec",
        str(spec_path),
    ]
    log_path = spec_path.parent / "blender.log"
    metrics_path = spec_path.parent / "blender-process.json"
    started = time.perf_counter()
    peak_rss_bytes = 0
    peak_private_bytes = 0
    samples = 0
    memory_available = False
    psutil_module = None
    try:
        import psutil as psutil_module  # type: ignore[import-not-found]
    except ImportError:
        psutil_module = None

    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        root_process = None
        if psutil_module is not None:
            try:
                root_process = psutil_module.Process(process.pid)
                memory_available = True
            except psutil_module.Error:
                root_process = None
        while process.poll() is None:
            if root_process is not None:
                rss_bytes = 0
                private_bytes = 0
                try:
                    process_tree = [root_process, *root_process.children(recursive=True)]
                except psutil_module.Error:
                    process_tree = [root_process]
                for item in process_tree:
                    try:
                        memory = item.memory_info()
                        rss_bytes += int(getattr(memory, "rss", 0))
                        private_value = getattr(memory, "private", None)
                        if private_value is None:
                            try:
                                private_value = getattr(item.memory_full_info(), "uss", 0)
                            except psutil_module.Error:
                                private_value = 0
                        private_bytes += int(private_value or 0)
                    except psutil_module.Error:
                        continue
                peak_rss_bytes = max(peak_rss_bytes, rss_bytes)
                peak_private_bytes = max(peak_private_bytes, private_bytes)
                samples += 1
            time.sleep(0.10)
        returncode = int(process.wait())

    wall_seconds = time.perf_counter() - started
    log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    metrics = {
        "schema_version": 1,
        "spec_sha256": sha256_file(spec_path),
        "blender_path": str(blender.resolve()),
        "wall_seconds": wall_seconds,
        "returncode": returncode,
        "memory_sampling_available": memory_available,
        "memory_sample_period_ms": 100,
        "memory_samples": samples,
        "peak_process_tree_rss_bytes": peak_rss_bytes if memory_available else None,
        "peak_process_tree_private_bytes": (
            peak_private_bytes if memory_available and peak_private_bytes else None
        ),
        "log_path": log_path.name,
        "log_tail": log_lines[-20:],
    }
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if returncode:
        output = "\n".join(log_lines[-40:])
        raise RuntimeError(f"Blender rendered-observation worker failed:\n{output}")
    return metrics


def _validate_reused_spec(existing: Mapping[str, Any], requested: Mapping[str, Any]) -> None:
    for key, value in requested.items():
        if key == "output_dir":
            continue
        if existing.get(key) != value:
            raise ValueError(
                f"--reuse-render requested {key}={value!r}, but cached render owns "
                f"{key}={existing.get(key)!r}; rerender instead"
            )


def _model_paths() -> tuple[Any, Path, Path, Path, Path]:
    production = load_production_config()
    detector = Path(
        preferred_runtime_artifact(
            production.app.model.yolo_model,
            production.app.model.yolo_engine_path,
        )
    ).resolve()
    pose_value = production.app.model.topdown_pose_model
    if not pose_value:
        raise RuntimeError("production config has no top-down pose model")
    pose = Path(
        preferred_runtime_artifact(
            pose_value,
            production.app.model.topdown_pose_engine_path,
        )
    ).resolve()
    if not production.passage.model_path:
        raise RuntimeError("production config has no Passage model")
    passage = Path(production.passage.model_path).resolve()
    tracker = Path(production.app.model.tracker).resolve()
    for path in (detector, pose, passage, tracker):
        if not path.is_file():
            raise FileNotFoundError(path)
    return production, detector, pose, passage, tracker


def rendered_frame_set_sha256(output_dir: Path, manifest: Mapping[str, Any]) -> str:
    """Bind decoded RGB pixels, not unstable PNG container bytes."""
    digest = hashlib.sha256()
    rows = sorted(
        manifest.get("images") or (),
        key=lambda row: (int(row["source_frame"]), str(row["role"])),
    )
    if not rows:
        raise ValueError("render manifest contains no images")
    for row in rows:
        path = output_dir / str(row["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"could not decode rendered frame for binding: {path}")
        pixel_digest = hashlib.sha256()
        pixel_digest.update(
            f"{image.shape[0]}x{image.shape[1]}x{image.shape[2]}:{image.dtype}\n".encode("ascii")
        )
        pixel_digest.update(image.tobytes(order="C"))
        binding = (
            f"{int(row['source_frame'])}:{row['role']}:{pixel_digest.hexdigest()}\n"
        )
        digest.update(binding.encode("utf-8"))
    return digest.hexdigest()


def _frame_map(output_dir: Path, manifest: Mapping[str, Any]) -> dict[tuple[str, int], Path]:
    return {
        (str(row["role"]), int(row["source_frame"])): output_dir / str(row["path"])
        for row in manifest["images"]
    }


def _raw_detector_snapshot(
    result: Any,
    *,
    frame_index: int,
    timestamp_ms: float,
    original_shape: Sequence[int],
) -> dict[str, Any] | None:
    """Return compact original-pixel detector evidence for one camera frame."""
    rows = getattr(result, "detection_rows", None)
    if rows is None or not len(rows):
        return None
    height, width = (int(original_shape[0]), int(original_shape[1]))
    detector_shape = getattr(result, "detection_frame_shape", None)
    candidates: list[dict[str, Any]] = []
    for row in rows:
        bbox = tuple(float(value) for value in row[:4])
        if detector_shape is not None:
            bbox = detector_to_original_xyxy(bbox, detector_shape, (height, width))
        x1, y1, x2, y2 = (float(value) for value in bbox)
        box_width = max(0.0, x2 - x1)
        box_height = max(0.0, y2 - y1)
        candidates.append(
            {
                "bbox_px": [int(round(value)) for value in (x1, y1, x2, y2)],
                "bbox_width_fraction": round(box_width / max(width, 1), 6),
                "bbox_height_fraction": round(box_height / max(height, 1), 6),
                "bbox_center_x_fraction": round((x1 + x2) * 0.5 / max(width, 1), 6),
                "bbox_center_y_fraction": round((y1 + y2) * 0.5 / max(height, 1), 6),
                "confidence": round(float(row[4]), 6),
                "class_id": int(round(float(row[5]))) if len(row) > 5 else None,
            }
        )
    candidates.sort(key=lambda value: float(value["confidence"]), reverse=True)
    return {
        "frame_index": int(frame_index),
        "timestamp_ms": round(float(timestamp_ms), 3),
        "candidates": candidates,
    }


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, float(fraction))) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _production_tape(
    *,
    output_dir: Path,
    manifest: Mapping[str, Any],
    production: Any,
) -> tuple[RuntimeTape, dict[str, Any]]:
    fps = float(manifest["fps"])
    frame_count = int(manifest["source_frames"])
    frame_paths = _frame_map(output_dir, manifest)
    roles = (("inside", "A", 0), ("outside", "B", 1))
    input_width, input_height = tuple(int(value) for value in production.app.model.topdown_pose_input)
    detector_shape = (input_height, input_width)
    tracker_setup_started = time.perf_counter()
    tracker = create_person_tracker(production.app, frame_rates=[fps, fps])
    tracker_setup_seconds = time.perf_counter() - tracker_setup_started
    pair_seconds: list[float] = []
    peak_process_rss_bytes = 0
    memory_sampling_available = False
    process_memory = None
    try:
        import psutil  # type: ignore[import-not-found]

        process_memory = psutil.Process(os.getpid())
        memory_sampling_available = True
    except (ImportError, Exception):
        process_memory = None
    observations: list[dict[str, Any]] = []
    samples: list[CameraSample] = []
    boundaries: list[TrackBoundary] = []
    previous_known = {"A": set(), "B": set()}
    censored_births: set[tuple[str, int]] = set()
    stats = {
        role: {
            "detected_frames": [],
            "tracked_frames": [],
            "pose_matched_frames": [],
            "track_ids": set(),
            "raw_detector_first": None,
            "raw_detector_last": None,
            "raw_detector_timeline": [],
            "tracker_lifecycle_timeline": [],
        }
        for role, _, _ in roles
    }
    pose_stats = {
        "fresh_instances": 0,
        "cached_instances": 0,
    }
    started = time.perf_counter()
    last_timestamp_ms = 0.0
    try:
        for frame_index in range(frame_count):
            pair_started = time.perf_counter()
            timestamp_ms = frame_index / fps * 1000.0
            originals = [
                cv2.imread(str(frame_paths[("inside", frame_index)])),
                cv2.imread(str(frame_paths[("outside", frame_index)])),
            ]
            if any(frame is None for frame in originals):
                raise RuntimeError(f"could not read rendered frame {frame_index}")
            prepared = [
                prepare_detector_frame_for_shape(frame, detector_shape)
                for frame in originals
            ]
            tracked = tracker.track_frames(
                originals,
                stream_indices=[0, 1],
                detector_frames=prepared,
            )
            pose_stats["fresh_instances"] += int(
                getattr(tracker, "last_topdown_pose_fresh_instances", 0)
            )
            pose_stats["cached_instances"] += int(
                getattr(tracker, "last_topdown_pose_cached_instances", 0)
            )
            for role, slot_id, stream_index in roles:
                result = tracked[stream_index]
                samples.append(
                    CameraSample(
                        slot_id=slot_id,
                        camera_role=role,
                        timestamp_ms=timestamp_ms,
                        frame_index=frame_index,
                    )
                )
                known = set(int(value) for value in result.tracker_active_ids) | set(
                    int(value) for value in result.tracker_lost_ids
                )
                if frame_index == 0:
                    censored_births.update((slot_id, track_id) for track_id in known)
                for retired_id in sorted(previous_known[slot_id] - known):
                    boundaries.append(
                        TrackBoundary(
                            slot_id=slot_id,
                            camera_role=role,
                            local_track_id=retired_id,
                            kind="retired",
                            timestamp_ms=timestamp_ms,
                            frame_index=frame_index,
                        )
                    )
                previous_known[slot_id] = known
                detector_snapshot = _raw_detector_snapshot(
                    result,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    original_shape=originals[stream_index].shape[:2],
                )
                stats[role]["raw_detector_timeline"].append(
                    detector_snapshot
                    if detector_snapshot is not None
                    else {
                        "frame_index": int(frame_index),
                        "timestamp_ms": round(float(timestamp_ms), 3),
                        "candidates": [],
                    }
                )
                stats[role]["tracker_lifecycle_timeline"].append(
                    {
                        "frame_index": int(frame_index),
                        "timestamp_ms": round(float(timestamp_ms), 3),
                        "active_track_ids": sorted(
                            int(value) for value in result.tracker_active_ids
                        ),
                        "lost_track_ids": sorted(
                            int(value) for value in result.tracker_lost_ids
                        ),
                    }
                )
                if detector_snapshot is not None:
                    stats[role]["detected_frames"].append(frame_index)
                    if stats[role]["raw_detector_first"] is None:
                        stats[role]["raw_detector_first"] = detector_snapshot
                    stats[role]["raw_detector_last"] = detector_snapshot
                if result.person_tracks:
                    stats[role]["tracked_frames"].append(frame_index)
                if any(track.pose_keypoints is not None for track in result.person_tracks):
                    stats[role]["pose_matched_frames"].append(frame_index)
                height, width = originals[stream_index].shape[:2]
                for track in result.person_tracks:
                    track_id = int(track.track_id)
                    stats[role]["track_ids"].add(track_id)
                    points = track.pose_keypoints
                    pose_points = (
                        [[0.0, 0.0, 0.0] for _ in range(17)]
                        if points is None
                        else [list(map(float, point)) for point in points]
                    )
                    observations.append(
                        {
                            "slot_id": slot_id,
                            "camera_role": role,
                            "local_track_id": track_id,
                            "timestamp_ms": timestamp_ms,
                            "frame_index": frame_index,
                            "bbox": [int(value) for value in track.bbox],
                            "frame_size": [int(width), int(height)],
                            "detection_confidence": float(track.confidence),
                            "association": {
                                "stage": track.association_stage,
                                "cost": track.association_cost,
                                "margin": track.association_margin,
                                "reciprocal": track.association_reciprocal,
                            },
                            "pose_keypoints": pose_points,
                        }
                    )
            last_timestamp_ms = timestamp_ms
            pair_seconds.append(time.perf_counter() - pair_started)
            if process_memory is not None:
                try:
                    peak_process_rss_bytes = max(
                        peak_process_rss_bytes, int(process_memory.memory_info().rss)
                    )
                except Exception:
                    pass
    finally:
        tracker.close()

    for role, slot_id, _ in roles:
        for track_id in sorted(previous_known[slot_id]):
            boundaries.append(
                TrackBoundary(
                    slot_id=slot_id,
                    camera_role=role,
                    local_track_id=track_id,
                    kind="censored",
                    timestamp_ms=last_timestamp_ms,
                    frame_index=frame_count - 1,
                )
            )
    tape = RuntimeTape(
        tuple(observations),
        tuple(boundaries),
        censored_births=frozenset(censored_births),
        camera_samples=tuple(samples),
    )
    rendered_stats = {
        role: {
            key: sorted(value) if isinstance(value, set) else value
            for key, value in role_stats.items()
        }
        for role, role_stats in stats.items()
    }
    steady_pair_seconds = pair_seconds[1:] if len(pair_seconds) > 1 else []
    return tape, {
        "seconds": time.perf_counter() - started,
        "tracker_setup_seconds": tracker_setup_seconds,
        "first_pair_seconds": pair_seconds[0] if pair_seconds else None,
        "steady_pair_seconds_p50": _percentile(steady_pair_seconds, 0.50),
        "steady_pair_seconds_p95": _percentile(steady_pair_seconds, 0.95),
        "steady_pair_seconds_max": max(steady_pair_seconds) if steady_pair_seconds else None,
        "memory_sampling_available": memory_sampling_available,
        "peak_process_rss_bytes": (peak_process_rss_bytes if memory_sampling_available else None),
        "observation_count": len(observations),
        "boundary_count": len(boundaries),
        "censored_births": [list(value) for value in sorted(censored_births)],
        "pose": pose_stats,
        "roles": rendered_stats,
    }


def _write_tape(path: Path, tape: RuntimeTape) -> None:
    payload = {
        "schema_version": 1,
        "observations": list(tape.observations),
        "boundaries": [asdict(value) for value in tape.boundaries],
        "censored_births": [list(value) for value in sorted(tape.censored_births)],
        "camera_samples": [asdict(value) for value in tape.camera_samples],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output.resolve()
    if output_dir.exists() and not args.reuse_render:
        if not args.overwrite:
            raise FileExistsError(f"output exists; use --overwrite or --reuse-render: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources_before = source_bindings()
    production, detector_model, pose_model, passage_model, tracker_model = _model_paths()
    animation_glb = getattr(args, "animation_glb", None)
    actor_height_m = getattr(args, "actor_height_m", None)
    requested_spec = build_render_spec(
        output_dir=output_dir,
        direction=args.direction,
        fps=args.fps,
        duration_seconds=args.duration,
        width=args.width,
        height=args.height,
        route_x_m=args.route_x,
        clip=args.clip,
        animation_glb=animation_glb,
        actor_height_m=actor_height_m,
    )
    spec_path = output_dir / "render-spec.json"
    render_manifest_path = output_dir / "render-manifest.json"
    blender_process_metrics: dict[str, Any] | None = None
    if args.reuse_render:
        if not spec_path.is_file() or not render_manifest_path.is_file():
            raise FileNotFoundError("--reuse-render requires render-spec.json and render-manifest.json")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        _validate_reused_spec(spec, requested_spec)
    else:
        blender = discover_blender(args.blender)
        spec = {
            **requested_spec,
            "renderer": {
                "blender_version": _blender_version(blender),
                "worker_sha256": sha256_file(BLENDER_WORKER),
            },
        }
        spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        blender_process_metrics = _run_blender(blender, spec_path)
    if not render_manifest_path.is_file():
        raise FileNotFoundError(f"render manifest missing: {render_manifest_path}")
    render_manifest = json.loads(render_manifest_path.read_text(encoding="utf-8"))
    if render_manifest.get("spec_sha256") != sha256_file(spec_path):
        raise RuntimeError("render manifest is not bound to the current render specification")
    truth = physical_crossing(render_manifest, args.direction)
    coverage = passage_evaluation_coverage(render_manifest, truth)

    tape, perception = _production_tape(
        output_dir=output_dir,
        manifest=render_manifest,
        production=production,
    )
    handoff = perception_handoff_summary(
        perception,
        truth,
        fps=float(render_manifest["fps"]),
    )
    endpoints = perception_endpoint_summary(tape, truth)
    source_edge_timeline = perception_source_edge_timeline(
        tape,
        perception,
        truth,
    )
    tape_path = output_dir / "runtime-tape.json"
    _write_tape(tape_path, tape)

    runtime = SceneCrossingRuntime(checkpoint_path=passage_model, run_id=f"rendered-{args.direction}")
    scores: list[dict[str, Any]] = []

    def capture(_timestamp_ms: float, snapshot: Mapping[str, Any]) -> None:
        latest = snapshot.get("latest_scores")
        if latest:
            scores.append(dict(latest))

    passage_started = time.perf_counter()
    snapshot = replay_runtime_tape(runtime, tape, on_advance=capture)
    passage_seconds = time.perf_counter() - passage_started
    score_key = f"{args.direction}_probability"
    peak = max(scores, key=lambda row: float(row.get(score_key, 0.0))) if scores else None
    events = list(snapshot.get("events") or ())
    raw_expected_direction_emitted = any(
        str(event.get("direction")) == args.direction for event in events
    )
    expected_direction_emitted = (
        raw_expected_direction_emitted
        if coverage["decision_tail_complete"]
        else None
    )
    require_stable_source_binding(sources_before)
    perception_report = {
        **perception,
        "roles": {
            role: {
                key: value
                for key, value in role_stats.items()
                if key not in {
                    "raw_detector_timeline",
                    "tracker_lifecycle_timeline",
                }
            }
            for role, role_stats in (perception.get("roles") or {}).items()
        },
    }

    limitations = [
        "Camera placement follows the active recording-constrained synthetic profile; FOV, tilt and lens distortion are not calibrated intrinsics.",
        "The classroom mesh is approximate and has no supplied furniture. Lighting is a fixed pilot setup, not measured exposure or photometry.",
        "The Quaternius mannequin and authored motion are a detector-transfer starting point, not realistic body/clothing coverage.",
        "This route is one controlled crossing, not an independent busy-world distribution or a model-qualification benchmark.",
    ]
    if (int(spec["width"]), int(spec["height"])) == (
        FAST_RENDER_WIDTH,
        FAST_RENDER_HEIGHT,
    ):
        limitations.append(
            "The 640x360 render targets the detector's effective 16:9 content resolution for fast sweeps; confirm edge-sensitive observations at the 1920x1080 default because small render-sampling differences can change detector/tracker timing."
        )
    if not coverage["decision_tail_complete"]:
        limitations.insert(
            0,
            "The rendered tail is shorter than the fixed Passage decision delay plus one model sample; raw events and scores are diagnostic only, and event absence is not a model miss.",
        )

    report = {
        "schema_version": 1,
        "purpose": "Offline rendered-camera Passage observation pilot",
        "scope": (
            "Synthetic physical route only. RGB is rendered offline, then passed through the configured "
            "frozen detector, production TrackTrack, pose model/matcher and installed Passage runtime. "
            "No real labels or recordings enter optimization."
        ),
        "spec": {
            key: value
            for key, value in spec.items()
            if key not in {"scene_glb", "animation_glb", "output_dir"}
        },
        "physical_truth": truth,
        "coverage": coverage,
        "assets": {
            "scene_glb": {"path": _relative(SCENE_GLb), "sha256": sha256_file(SCENE_GLb)},
            "scene_json": {"path": _relative(SCENE_JSON), "sha256": sha256_file(SCENE_JSON)},
            "animation_glb": {
                "path": _relative(Path(spec["animation_glb"])),
                "sha256": sha256_file(Path(spec["animation_glb"])),
            },
            "detector": {"path": _relative(detector_model), "sha256": sha256_file(detector_model)},
            "pose": {"path": _relative(pose_model), "sha256": sha256_file(pose_model)},
            "passage": {"path": _relative(passage_model), "sha256": sha256_file(passage_model)},
            "tracker": {"path": _relative(tracker_model), "sha256": sha256_file(tracker_model)},
        },
        "renderer": {
            "version": (render_manifest.get("renderer") or {}).get("blender_version"),
            "worker": _relative(BLENDER_WORKER),
            "worker_sha256": (render_manifest.get("renderer") or {}).get("worker_sha256"),
            "frame_set_sha256": rendered_frame_set_sha256(output_dir, render_manifest),
            "render_seconds": float(render_manifest.get("render_seconds", 0.0)),
            "total_seconds": float(render_manifest.get("total_seconds", 0.0)),
            "useful_seconds_per_wall_second": round(
                float(render_manifest["duration_seconds"])
                / max(float(render_manifest.get("render_seconds", 0.0)), 1e-9),
                6,
            ),
            "process": blender_process_metrics,
        },
        "perception": perception_report,
        "perception_handoff": handoff,
        "perception_endpoints": endpoints,
        "perception_source_edge_timeline": source_edge_timeline,
        "runtime_tape": {"path": tape_path.name, "sha256": sha256_file(tape_path)},
        "passage": {
            "seconds": passage_seconds,
            "peak_expected_direction": peak,
            "events": events,
            "raw_expected_direction_emitted": raw_expected_direction_emitted,
            "expected_direction_emitted": expected_direction_emitted,
            "support_edges": snapshot.get("recent_support_edges") or [],
            "support_decisions": snapshot.get("recent_support_decisions") or [],
        },
        "source_binding": {
            "files": len(sources_before),
            "sha256": _binding_digest(sources_before),
        },
        "limitations": limitations,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"report": _relative(report_path), **report}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage render",
        description="Render one synthetic doorway crossing through production perception and Passage.",
    )
    parser.add_argument("--direction", choices=("entry", "exit"), default="entry")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--duration", type=float, default=3.2)
    parser.add_argument("--width", type=int, default=DEFAULT_RENDER_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_RENDER_HEIGHT)
    parser.add_argument("--route-x", type=float, default=2.90)
    parser.add_argument("--clip", default="Walk_Loop")
    parser.add_argument(
        "--animation-glb",
        type=Path,
        help="optional authored/retargeted actor GLB; its exact path and SHA are bound into the report",
    )
    parser.add_argument(
        "--actor-height-m",
        type=float,
        help="optional physical actor height target in metres; uniformly scales the imported actor",
    )
    parser.add_argument("--blender", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="generated output directory; defaults to training/output/rendered-observation/pilot-DIRECTION",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--reuse-render",
        action="store_true",
        help="reuse an existing render-manifest and PNG frames, then rerun perception/Passage",
    )
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = DEFAULT_OUTPUT_ROOT / f"pilot-{args.direction}"
    result = run(args)
    summary = {
        "report": result["report"],
        "direction": result["physical_truth"]["direction"],
        "crossing_ms": result["physical_truth"]["timestamp_ms"],
        "observations": result["perception"]["observation_count"],
        "handoff": result["perception_handoff"],
        "endpoints": result["perception_endpoints"],
        "peak": result["passage"]["peak_expected_direction"],
        "events": result["passage"]["events"],
        "decision_tail_complete": result["coverage"]["decision_tail_complete"],
        "expected_direction_emitted": result["passage"]["expected_direction_emitted"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
