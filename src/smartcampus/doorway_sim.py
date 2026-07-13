from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import csv
import json
import math
import random
import time
from pathlib import Path
from statistics import mean
from typing import Iterable

from .passage_counter import DoorPassageCounter, PassageCounterConfig
from .types import PersonTrack


@dataclass(slots=True)
class SimCamera:
    camera_id: str = "camera"
    name: str = "Camera"
    role: str = "hall_facing"
    position: tuple[float, float, float] = (0.72, -0.05, 1.35)
    yaw_deg: float = 180.0
    pitch_deg: float = -5.0
    fov_deg: float = 76.0
    width: int = 1280
    height: int = 720
    fps: float = 30.0


@dataclass(slots=True)
class SimDoor:
    center: tuple[float, float, float] = (0.0, 0.0, 1.05)
    width: float = 1.05
    height: float = 2.1
    threshold_y: float = 0.0


@dataclass(slots=True)
class SimScene:
    version: int = 1
    room_size: tuple[float, float, float] = (4.2, 5.0, 2.7)
    door: SimDoor = field(default_factory=SimDoor)
    camera: SimCamera = field(default_factory=SimCamera)
    cameras: tuple[SimCamera, ...] = ()
    source_schema: str = "legacy"
    entry_lane_x: float = 0.45
    entry_start_y: float = -2.35
    entry_end_y: float = 0.85
    entry_commit_y: float = -0.18
    lane_width: float = 1.05
    hall_near_y: float = -0.18
    hall_far_y: float = -1.15
    hall_route_half_width: float = 1.85


@dataclass(slots=True)
class SimConfig:
    count: int = 160
    seed: int = 7
    min_frames: int = 18
    max_frames: int = 96
    entry_fraction: float = 0.45
    jitter_px: float = 3.0
    missing_frame_rate: float = 0.015
    fragmentation_rate: float = 0.0
    min_body_height: float = 1.45
    max_body_height: float = 1.95
    min_body_width: float = 0.36
    max_body_width: float = 0.70
    max_approach_angle_deg: float = 26.0
    entry_pause_fraction: float = 0.28
    min_linger_fraction: float = 0.10
    max_linger_fraction: float = 0.45
    camera_profiles: tuple[str, ...] = ("arducam_b0497_1080p60", "elp_16mp_1080p30")
    camera_profile_by_role: dict[str, str] = field(
        default_factory=lambda: {
            "hall_facing": "arducam_b0497_1080p60",
            "inside_facing": "elp_16mp_1080p30",
        }
    )
    camera_slots: tuple[str, ...] = ("A", "B")
    observation_fps: tuple[float, ...] = (5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0)
    observation_fps_weights: tuple[float, ...] = (0.15, 0.18, 0.24, 0.18, 0.15, 0.04, 0.03, 0.03)
    min_route_seconds: float = 1.2
    max_route_seconds: float = 6.0
    camera_yaw_jitter_deg: float = 5.0
    camera_pitch_jitter_deg: float = 3.0
    camera_height_jitter_m: float = 0.08
    terminal_x_jitter_m: float = 0.08
    min_track_visible_frames: int = 6
    track_lost_tail_frames: int = 4
    reject_unobservable_entries: bool = True
    min_observable_commit_ms: float = 100.0


@dataclass(slots=True)
class SimFrame:
    frame_index: int
    timestamp_ms: float
    track_id: int
    bbox_xyxy: tuple[int, int, int, int] | None
    visible_fraction: float


@dataclass(slots=True)
class SimSample:
    sample_id: str
    label: str
    negative_subtype: str | None
    frames: list[SimFrame]
    params: dict[str, float | int | str | bool | None]


@dataclass(slots=True)
class SimPairedEpisode:
    episode_id: str
    label: str
    path_type: str
    outside_sample: SimSample
    inside_sample: SimSample


CAMERA_PROFILE_SPECS: dict[str, dict[str, float | int | str]] = {
    # camera.md: Arducam B0497C / IMX678 practical SmartCampus profile:
    # DirectShow/YUY2 1920 x 1080 @ 60 fps; selected for ~80-90 degree terminal framing.
    "arducam_b0497_1080p60": {"width": 1920, "height": 1080, "fps": 60.0, "fov_deg": 88.0},
    # camera.md: Arducam B0496 / IMX462 listed 1080p60, 85 degree HFOV.
    "arducam_b0496_1080p60": {"width": 1920, "height": 1080, "fps": 60.0, "fov_deg": 85.0},
    # camera.md: validated Windows/Jetson 16MP ELP mode, retaining its native-ish 4:3 framing.
    "elp_16mp_1080p30": {"width": 2320, "height": 1744, "fps": 30.0, "fov_deg": 80.0},
    # Useful lower-res/high-FPS stress profile from camera.md Arducam modes.
    "arducam_b0497_720p90": {"width": 1280, "height": 720, "fps": 90.0, "fov_deg": 88.0},
}


def scene_from_dict(payload: dict) -> SimScene:
    if payload.get("schema_version") and isinstance(payload.get("objects"), list):
        return _scene_from_builder_payload(payload)
    door_payload = payload.get("door") or {}
    camera_payload = payload.get("camera") or {}
    return SimScene(
        version=int(payload.get("version", 1)),
        room_size=_tuple3(payload.get("room_size"), (4.2, 5.0, 2.7)),
        door=SimDoor(
            center=_tuple3(door_payload.get("center"), (0.0, 0.0, 1.05)),
            width=float(door_payload.get("width", 1.05)),
            height=float(door_payload.get("height", 2.1)),
            threshold_y=float(door_payload.get("threshold_y", 0.0)),
        ),
        camera=SimCamera(
            camera_id=str(camera_payload.get("camera_id", "camera")),
            name=str(camera_payload.get("name", "Camera")),
            role=str(camera_payload.get("role", "hall_facing")),
            position=_tuple3(camera_payload.get("position"), (0.72, -0.05, 1.35)),
            yaw_deg=float(camera_payload.get("yaw_deg", 180.0)),
            pitch_deg=float(camera_payload.get("pitch_deg", -5.0)),
            fov_deg=float(camera_payload.get("fov_deg", 76.0)),
            width=int(camera_payload.get("width", 1280)),
            height=int(camera_payload.get("height", 720)),
            fps=float(camera_payload.get("fps", 30.0)),
        ),
        cameras=tuple(
            SimCamera(
                camera_id=str(item.get("camera_id", item.get("id", f"camera_{index + 1}"))),
                name=str(item.get("name", f"Camera {index + 1}")),
                role=str(item.get("role", "hall_facing")),
                position=_tuple3(item.get("position"), (0.72, -0.05, 1.35)),
                yaw_deg=float(item.get("yaw_deg", 180.0)),
                pitch_deg=float(item.get("pitch_deg", -5.0)),
                fov_deg=float(item.get("fov_deg", 76.0)),
                width=int(item.get("width", 1280)),
                height=int(item.get("height", 720)),
                fps=float(item.get("fps", 30.0)),
            )
            for index, item in enumerate(payload.get("cameras") or ())
        ),
        source_schema=str(payload.get("source_schema", "legacy")),
        entry_lane_x=float(payload.get("entry_lane_x", 0.45)),
        entry_start_y=float(payload.get("entry_start_y", -2.2)),
        entry_end_y=float(payload.get("entry_end_y", 0.95)),
        entry_commit_y=float(payload.get("entry_commit_y", -0.18)),
        lane_width=float(payload.get("lane_width", 1.05)),
        hall_near_y=float(payload.get("hall_near_y", -0.18)),
        hall_far_y=float(payload.get("hall_far_y", -1.15)),
        hall_route_half_width=float(payload.get("hall_route_half_width", 1.85)),
    )


def scene_to_dict(scene: SimScene) -> dict:
    return asdict(scene)


def default_scene() -> SimScene:
    return SimScene()


def load_scene(path: Path | None) -> SimScene:
    if path is None:
        return default_scene()
    return scene_from_dict(json.loads(path.read_text(encoding="utf-8")))


def generate_samples(scene: SimScene, config: SimConfig) -> list[SimSample]:
    started = time.perf_counter()
    rng = random.Random(config.seed)
    samples: list[SimSample] = []
    rejected_invisible = 0
    rejected_unobservable_entries = 0
    entry_types = ("direct_entry", "pause_then_enter", "left_sweep_entry", "right_sweep_entry", "near_camera_entry")
    negative_types = (
        "walk_past_near",
        "walk_past_far",
        "turn_away",
        "half_enter_back_out",
        "half_enter_back_out",
        "pause_near_threshold",
        "pause_near_threshold",
        "pause_near_threshold",
        "pass_beside",
        "edge_clip_no_cross",
        "edge_clip_no_cross",
        "stand_then_leave",
    )
    attempts = 0
    max_attempts = max(config.count * 30, config.count + 100)
    while len(samples) < config.count and attempts < max_attempts:
        attempts += 1
        index = len(samples)
        intended_entry = rng.random() < config.entry_fraction
        subtype = rng.choice(entry_types) if intended_entry else negative_types[index % len(negative_types)]
        authored_camera = rng.choice(scene.cameras) if scene.cameras else None
        profile_id = (
            config.camera_profile_by_role.get(authored_camera.role, "arducam_b0497_1080p60")
            if authored_camera
            else rng.choice(config.camera_profiles or ("arducam_b0497_1080p60",))
        )
        slot_id = authored_camera.camera_id if authored_camera else rng.choice(config.camera_slots or ("A",))
        if config.observation_fps:
            effective_fps = (
                rng.choices(config.observation_fps, weights=config.observation_fps_weights, k=1)[0]
                if len(config.observation_fps_weights) == len(config.observation_fps)
                else rng.choice(config.observation_fps)
            )
        else:
            effective_fps = None
        sample_scene = _scene_for_camera_variant(
            scene,
            profile_id=profile_id,
            slot_id=slot_id,
            authored_camera=authored_camera,
            effective_fps=effective_fps,
            rng=rng,
            config=config,
        )
        if config.observation_fps:
            route_seconds = rng.uniform(config.min_route_seconds, config.max_route_seconds)
            frames = max(3, round(route_seconds * sample_scene.camera.fps) + 1)
        else:
            route_seconds = None
            frames = rng.randint(config.min_frames, config.max_frames)
        sample = _generate_sample(
            sample_scene,
            rng,
            sample_id=f"sim-{config.seed}-{index:05d}",
            intended_entry=intended_entry,
            negative_subtype=subtype,
            frame_count=frames,
            jitter_px=config.jitter_px,
            missing_frame_rate=config.missing_frame_rate,
            fragmentation_rate=config.fragmentation_rate,
            min_body_height=config.min_body_height,
            max_body_height=config.max_body_height,
            min_body_width=config.min_body_width,
            max_body_width=config.max_body_width,
            max_approach_angle_deg=config.max_approach_angle_deg,
            entry_pause_fraction=config.entry_pause_fraction,
            min_linger_fraction=config.min_linger_fraction,
            max_linger_fraction=config.max_linger_fraction,
            camera_profile_id=profile_id,
            camera_slot_id=slot_id,
            track_lost_tail_frames=config.track_lost_tail_frames,
            min_observable_commit_ms=config.min_observable_commit_ms,
        )
        sample.params["route_seconds"] = round(route_seconds, 3) if route_seconds is not None else round(frames / sample_scene.camera.fps, 3)
        sample.params["native_camera_fps"] = CAMERA_PROFILE_SPECS.get(profile_id, {}).get("fps", authored_camera.fps if authored_camera else None)
        if bool(sample.params.get("out_of_scope_unobservable_entry")) and config.reject_unobservable_entries:
            rejected_unobservable_entries += 1
            continue
        if _visible_frame_count(sample.frames) < config.min_track_visible_frames:
            rejected_invisible += 1
            continue
        samples.append(sample)
    if len(samples) < config.count:
        raise RuntimeError(
            f"only generated {len(samples)} visible doorway tracks after {attempts} attempts; "
            f"relax min_track_visible_frames or inspect the scene"
        )
    elapsed = time.perf_counter() - started
    for sample in samples:
        sample.params["generator_seconds_total"] = round(elapsed, 6)
        sample.params["generator_samples_per_second"] = round(len(samples) / max(elapsed, 1e-9), 2)
        sample.params["generator_rejected_invisible_tracks"] = rejected_invisible
        sample.params["generator_rejected_unobservable_entries"] = rejected_unobservable_entries
    return samples


def generate_paired_episodes(scene: SimScene, config: SimConfig) -> list[SimPairedEpisode]:
    """Project one physical route into the deployed outside and inside cameras.

    This harness assumes detector/tracker coherence, so it intentionally omits
    bbox jitter, missing detections, and fragmentation. Those belong to the
    upstream tracking benchmark, not the entry episode state machine.
    """
    outside_camera = next((camera for camera in scene.cameras if camera.role == "hall_facing"), None)
    inside_camera = next((camera for camera in scene.cameras if camera.role == "inside_facing"), None)
    if outside_camera is None or inside_camera is None:
        raise ValueError("paired doorway simulation requires hall-facing and inside-facing cameras")

    rng = random.Random(config.seed)
    episodes: list[SimPairedEpisode] = []
    entry_types = ("direct_entry", "pause_then_enter", "left_sweep_entry", "right_sweep_entry", "near_camera_entry")
    negative_types = (
        "walk_past_near",
        "walk_past_far",
        "turn_away",
        "half_enter_back_out",
        "pause_near_threshold",
        "pass_beside",
        "edge_clip_no_cross",
        "stand_then_leave",
    )
    attempts = 0
    while len(episodes) < config.count and attempts < max(config.count * 20, 100):
        attempts += 1
        index = len(episodes)
        intended_entry = rng.random() < config.entry_fraction
        path_type = rng.choice(entry_types) if intended_entry else negative_types[index % len(negative_types)]
        route_seconds = rng.uniform(config.min_route_seconds, config.max_route_seconds)
        route_seed = rng.randrange(1, 2**31)
        samples_by_role: dict[str, SimSample] = {}
        for camera in (outside_camera, inside_camera):
            profile_id = config.camera_profile_by_role[camera.role]
            effective_fps = _choose_observation_fps(config, rng)
            sample_scene = _scene_for_camera_variant(
                scene,
                profile_id=profile_id,
                slot_id=camera.camera_id,
                authored_camera=camera,
                effective_fps=effective_fps,
                rng=rng,
                config=config,
            )
            frame_count = max(3, round(route_seconds * sample_scene.camera.fps) + 1)
            sample = _generate_sample(
                sample_scene,
                random.Random(route_seed),
                sample_id=f"episode-{config.seed}-{index:05d}-{camera.role}",
                intended_entry=intended_entry,
                negative_subtype=path_type,
                frame_count=frame_count,
                jitter_px=0.0,
                missing_frame_rate=0.0,
                fragmentation_rate=0.0,
                min_body_height=config.min_body_height,
                max_body_height=config.max_body_height,
                min_body_width=config.min_body_width,
                max_body_width=config.max_body_width,
                max_approach_angle_deg=config.max_approach_angle_deg,
                entry_pause_fraction=config.entry_pause_fraction,
                min_linger_fraction=config.min_linger_fraction,
                max_linger_fraction=config.max_linger_fraction,
                camera_profile_id=profile_id,
                camera_slot_id=camera.camera_id,
                track_lost_tail_frames=config.track_lost_tail_frames,
                min_observable_commit_ms=config.min_observable_commit_ms,
            )
            sample.params["route_seconds"] = round(route_seconds, 3)
            sample.params["paired_route_seed"] = route_seed
            samples_by_role[camera.role] = sample

        outside_sample = samples_by_role["hall_facing"]
        inside_sample = samples_by_role["inside_facing"]
        if _visible_frame_count(outside_sample.frames) < config.min_track_visible_frames:
            continue
        if intended_entry and inside_sample.label != "entry":
            continue
        label = "entry" if intended_entry else "not_entry"
        episodes.append(
            SimPairedEpisode(
                episode_id=f"episode-{config.seed}-{index:05d}",
                label=label,
                path_type=path_type,
                outside_sample=outside_sample,
                inside_sample=inside_sample,
            )
        )
    if len(episodes) < config.count:
        raise RuntimeError(f"only generated {len(episodes)} paired episodes after {attempts} attempts")
    return episodes


def _choose_observation_fps(config: SimConfig, rng: random.Random) -> float:
    if not config.observation_fps:
        return 30.0
    if len(config.observation_fps_weights) == len(config.observation_fps):
        return float(rng.choices(config.observation_fps, weights=config.observation_fps_weights, k=1)[0])
    return float(rng.choice(config.observation_fps))


def write_dataset(scene: SimScene, samples: list[SimSample], output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scene.json").write_text(json.dumps(scene_to_dict(scene), indent=2), encoding="utf-8")

    samples_path = output_dir / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(_sample_to_dict(sample), separators=(",", ":")) + "\n")

    features = [_features_for_sample(sample) for sample in samples]
    features_path = output_dir / "features.csv"
    with features_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(features[0].keys()) if features else ["sample_id"])
        writer.writeheader()
        writer.writerows(features)

    report = evaluate_samples(scene, samples)
    generation_rates = [
        float(sample.params["generator_samples_per_second"])
        for sample in samples
        if isinstance(sample.params.get("generator_samples_per_second"), (int, float))
    ]
    report.update(
        {
            "sample_count": len(samples),
            "entry_count": sum(1 for sample in samples if sample.label == "entry"),
            "not_entry_count": sum(1 for sample in samples if sample.label == "not_entry"),
            "camera_profile_counts": _param_counts(samples, "camera_profile"),
            "camera_slot_counts": _param_counts(samples, "camera_slot"),
            "path_type_counts": _param_counts(samples, "path_type"),
            "samples_path": str(samples_path),
            "features_path": str(features_path),
            "generation_samples_per_second": round(generation_rates[0], 2) if generation_rates else None,
        }
    )
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_samples(scene: SimScene, samples: Iterable[SimSample]) -> dict:
    rows = []
    false_positive = missed = 0
    for sample in samples:
        frame_width = int(sample.params.get("frame_width") or scene.camera.width)
        frame_height = int(sample.params.get("frame_height") or scene.camera.height)
        fps = float(sample.params.get("fps") or scene.camera.fps)
        counter = DoorPassageCounter(
            PassageCounterConfig(
                event_direction="entry",
                min_secondary_progress_ratio=0.0,
            )
        )
        events = []
        last_frame_index = 0
        for frame in sample.frames:
            last_frame_index = frame.frame_index
            tracks = []
            if frame.bbox_xyxy is not None:
                tracks.append(PersonTrack(track_id=frame.track_id, bbox=frame.bbox_xyxy, confidence=0.9, class_id=0, class_name="person"))
            events.extend(
                counter.update(
                    tracks=tracks,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    frame_index=frame.frame_index,
                    timestamp_ms=frame.timestamp_ms,
                )
            )
        for offset in range(1, 10):
            events.extend(
                counter.update(
                    tracks=[],
                    frame_width=frame_width,
                    frame_height=frame_height,
                    frame_index=last_frame_index + offset,
                    timestamp_ms=((last_frame_index + offset) / fps) * 1000.0,
                )
            )
        predicted_entry = bool(events)
        expected_entry = sample.label == "entry"
        false_positive += int(predicted_entry and not expected_entry)
        missed += int(expected_entry and not predicted_entry)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "label": sample.label,
                "negative_subtype": sample.negative_subtype,
                "predicted_entry": predicted_entry,
                "event_count": len(events),
                "decision_reason": counter.decisions[-1].reason if counter.decisions else "none",
            }
        )
    total = len(rows)
    correct = sum(1 for row in rows if (row["label"] == "entry") == bool(row["predicted_entry"]))
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 4) if total else None,
        "false_positive": false_positive,
        "missed": missed,
        "results": rows,
    }


def _param_counts(samples: Iterable[SimSample], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        value = str(sample.params.get(key) or "unknown")
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _generate_sample(
    scene: SimScene,
    rng: random.Random,
    *,
    sample_id: str,
    intended_entry: bool,
    negative_subtype: str | None,
    frame_count: int,
    jitter_px: float,
    missing_frame_rate: float,
    fragmentation_rate: float,
    min_body_height: float,
    max_body_height: float,
    min_body_width: float,
    max_body_width: float,
    max_approach_angle_deg: float,
    entry_pause_fraction: float,
    min_linger_fraction: float,
    max_linger_fraction: float,
    camera_profile_id: str,
    camera_slot_id: str,
    track_lost_tail_frames: int,
    min_observable_commit_ms: float,
) -> SimSample:
    body_height = rng.uniform(min_body_height, max_body_height)
    body_width = rng.uniform(min_body_width, max_body_width)
    lane_offset = rng.uniform(-scene.lane_width * 0.5, scene.lane_width * 0.5)
    hall_y_min = min(scene.hall_far_y, scene.hall_near_y)
    hall_y_max = max(scene.hall_far_y, scene.hall_near_y)
    x_start = rng.uniform(scene.entry_lane_x - scene.hall_route_half_width, scene.entry_lane_x + scene.hall_route_half_width)
    y_start = rng.uniform(hall_y_min, hall_y_max)
    door_half_width = scene.door.width * 0.5
    x_target = _clamp(scene.entry_lane_x + lane_offset, -door_half_width * 0.86, door_half_width * 0.86)
    y_end = scene.entry_end_y + rng.uniform(0.0, 0.7)
    approach_angle_deg = rng.uniform(-max_approach_angle_deg, max_approach_angle_deg)
    x_end = _clamp(
        x_target + (math.tan(math.radians(approach_angle_deg)) * 0.22),
        -door_half_width * 0.9,
        door_half_width * 0.9,
    )
    if negative_subtype == "left_sweep_entry":
        x_start = scene.entry_lane_x - rng.uniform(scene.door.width * 0.9, scene.hall_route_half_width)
    elif negative_subtype == "right_sweep_entry":
        x_start = scene.entry_lane_x + rng.uniform(scene.door.width * 0.9, scene.hall_route_half_width)
    elif negative_subtype == "near_camera_entry":
        cam_x, cam_y, _ = scene.camera.position
        x_start = cam_x + rng.uniform(-0.28, 0.28)
        y_start = cam_y - rng.uniform(0.18, 0.75)
    pause_fraction = rng.uniform(0.15, 0.35)
    linger_fraction = rng.uniform(min_linger_fraction, max_linger_fraction)
    track_id = 1
    current_track_id = track_id
    frames: list[SimFrame] = []
    centers_x: list[float] = []
    centers_y: list[float] = []
    visible_centers_x: list[float] = []
    visible_centers_y: list[float] = []
    for frame_index in range(frame_count):
        t = frame_index / max(1, frame_count - 1)
        progress = _ease_in_out(t)
        x, y = _path_position(
            scene,
            progress,
            x_start,
            x_end,
            y_start,
            y_end,
            intended_entry=intended_entry,
            negative_subtype=negative_subtype,
            pause_fraction=pause_fraction,
            entry_pause_fraction=entry_pause_fraction,
            linger_fraction=linger_fraction,
        )
        centers_x.append(x)
        centers_y.append(y)
        x += math.sin(t * math.tau * rng.uniform(0.4, 1.6)) * rng.uniform(0.0, 0.045)
        bbox = _project_body_bbox(scene, x, y, body_width, body_height)
        visible = 0.0
        if bbox is not None:
            bbox, visible = _clip_bbox(bbox, scene.camera.width, scene.camera.height)
            if bbox is not None and jitter_px > 0:
                bbox = _jitter_bbox(rng, bbox, jitter_px, scene.camera.width, scene.camera.height)
        if rng.random() < missing_frame_rate:
            bbox = None
            visible = 0.0
        if bbox is not None and rng.random() < fragmentation_rate:
            current_track_id += 1
        if bbox is not None and visible > 0.0:
            visible_centers_x.append(x)
            visible_centers_y.append(y)
        frames.append(
            SimFrame(
                frame_index=frame_index,
                timestamp_ms=(frame_index / scene.camera.fps) * 1000.0,
                track_id=current_track_id,
                bbox_xyxy=bbox,
                visible_fraction=round(visible, 4),
            )
        )
    max_center_y = max(centers_y) if centers_y else y_start
    final_center_y = centers_y[-1] if centers_y else y_start
    final_center_x = centers_x[-1] if centers_x else x_start
    crossed_threshold = max_center_y >= scene.door.threshold_y
    finished_inside_door = abs(final_center_x - scene.door.center[0]) <= door_half_width * 0.98
    world_committed_entry = max_center_y >= scene.entry_commit_y and final_center_y >= scene.entry_commit_y and finished_inside_door
    visible_after_commit = sum(1 for value in visible_centers_y if value >= scene.entry_commit_y)
    visible_after_threshold = sum(1 for value in visible_centers_y if value >= scene.door.threshold_y)
    min_observable_commit_frames = max(2, math.ceil((max(0.0, min_observable_commit_ms) / 1000.0) * scene.camera.fps))
    observable_commit = visible_after_commit >= min_observable_commit_frames
    max_visible_center_y = max(visible_centers_y) if visible_centers_y else None
    last_visible_center_y = visible_centers_y[-1] if visible_centers_y else None
    last_visible_center_x = visible_centers_x[-1] if visible_centers_x else None
    hall_camera_provisional = (
        scene.source_schema == "doorway_scene_builder_v1"
        and scene.camera.role == "hall_facing"
        and world_committed_entry
    )
    committed_entry = world_committed_entry and (observable_commit or hall_camera_provisional)
    label = "entry" if committed_entry else "not_entry"
    route_frame_count = len(frames)
    frames = _trim_to_observed_track(frames, max_tail_missing=track_lost_tail_frames)
    return SimSample(
        sample_id=sample_id,
        label=label,
        negative_subtype=negative_subtype,
        frames=frames,
        params={
            "body_height": round(body_height, 3),
            "body_width": round(body_width, 3),
            "lane_offset": round(lane_offset, 3),
            "hall_start_x": round(x_start, 3),
            "hall_start_y": round(y_start, 3),
            "door_target_x": round(x_target, 3),
            "approach_angle_deg": round(approach_angle_deg, 2),
            "frame_count": len(frames),
            "route_frame_count": route_frame_count,
            "path_type": negative_subtype or "entry",
            "camera_profile": camera_profile_id,
            "camera_slot": camera_slot_id,
            "frame_width": scene.camera.width,
            "frame_height": scene.camera.height,
            "fps": round(scene.camera.fps, 3),
            "fov_deg": round(scene.camera.fov_deg, 3),
            "camera_x": round(scene.camera.position[0], 3),
            "camera_y": round(scene.camera.position[1], 3),
            "camera_height": round(scene.camera.position[2], 3),
            "camera_yaw_deg": round(scene.camera.yaw_deg, 3),
            "camera_pitch_deg": round(scene.camera.pitch_deg, 3),
            "entry_pause_fraction": round(entry_pause_fraction, 3),
            "linger_fraction": round(linger_fraction, 3),
            "intended_entry": intended_entry,
            "door_threshold_y": round(scene.door.threshold_y, 3),
            "entry_commit_y": round(scene.entry_commit_y, 3),
            "max_center_y": round(max_center_y, 3),
            "final_center_y": round(final_center_y, 3),
            "final_center_x": round(final_center_x, 3),
            "max_visible_center_y": None if max_visible_center_y is None else round(max_visible_center_y, 3),
            "last_visible_center_y": None if last_visible_center_y is None else round(last_visible_center_y, 3),
            "last_visible_center_x": None if last_visible_center_x is None else round(last_visible_center_x, 3),
            "visible_after_commit_count": visible_after_commit,
            "visible_after_threshold_count": visible_after_threshold,
            "min_observable_commit_frames": min_observable_commit_frames,
            "min_observable_commit_ms": round(max(0.0, min_observable_commit_ms), 3),
            "visible_path_ratio": round(_visible_frame_count(frames) / max(1, len(frames)), 4),
            "crossed_threshold": crossed_threshold,
            "finished_inside_door": finished_inside_door,
            "world_committed_entry": world_committed_entry,
            "observable_commit": observable_commit,
            "hall_camera_provisional": hall_camera_provisional,
            "committed_entry": committed_entry,
            "out_of_scope_unobservable_entry": bool(
                intended_entry and world_committed_entry and not observable_commit and not hall_camera_provisional
            ),
        },
    )


def _scene_for_camera_variant(
    scene: SimScene,
    *,
    profile_id: str,
    slot_id: str,
    authored_camera: SimCamera | None,
    effective_fps: float | None,
    rng: random.Random,
    config: SimConfig,
) -> SimScene:
    if authored_camera is not None:
        spec = CAMERA_PROFILE_SPECS.get(profile_id, CAMERA_PROFILE_SPECS["arducam_b0497_1080p60"])
        native_fps = float(spec["fps"])
        camera = replace(
            authored_camera,
            position=(
                authored_camera.position[0] + rng.uniform(-config.terminal_x_jitter_m, config.terminal_x_jitter_m),
                authored_camera.position[1] + rng.uniform(-0.05, 0.05),
                authored_camera.position[2] + rng.uniform(-config.camera_height_jitter_m, config.camera_height_jitter_m),
            ),
            yaw_deg=authored_camera.yaw_deg + rng.uniform(-config.camera_yaw_jitter_deg, config.camera_yaw_jitter_deg),
            pitch_deg=authored_camera.pitch_deg + rng.uniform(-config.camera_pitch_jitter_deg, config.camera_pitch_jitter_deg),
            width=int(spec["width"]),
            height=int(spec["height"]),
            fov_deg=float(spec["fov_deg"]),
            fps=min(float(effective_fps or native_fps), native_fps),
        )
        return replace(scene, camera=camera)
    spec = CAMERA_PROFILE_SPECS.get(profile_id, CAMERA_PROFILE_SPECS["arducam_b0497_1080p60"])
    camera = replace(
        scene.camera,
        width=int(spec["width"]),
        height=int(spec["height"]),
        fov_deg=float(spec["fov_deg"]),
        fps=float(effective_fps or spec["fps"]),
    )
    slot_sign = -1.0 if str(slot_id).upper() == "B" else 1.0
    base_x = abs(scene.camera.position[0]) * slot_sign
    base_lane_x = abs(scene.entry_lane_x) * slot_sign
    camera_x = base_x + rng.uniform(-config.terminal_x_jitter_m, config.terminal_x_jitter_m) * slot_sign
    camera_yaw = 180.0 + rng.uniform(-config.camera_yaw_jitter_deg, config.camera_yaw_jitter_deg)
    if slot_sign < 0:
        camera_yaw = -180.0 + rng.uniform(-config.camera_yaw_jitter_deg, config.camera_yaw_jitter_deg)
    camera = replace(
        camera,
        position=(
            camera_x,
            camera.position[1] + rng.uniform(-0.05, 0.05),
            camera.position[2] + rng.uniform(-config.camera_height_jitter_m, config.camera_height_jitter_m),
        ),
        yaw_deg=camera_yaw,
        pitch_deg=camera.pitch_deg + rng.uniform(-config.camera_pitch_jitter_deg, config.camera_pitch_jitter_deg),
    )
    return replace(
        scene,
        camera=camera,
        entry_lane_x=base_lane_x + rng.uniform(-0.08, 0.08) * slot_sign,
    )


def _scene_from_builder_payload(payload: dict) -> SimScene:
    objects = [item for item in payload.get("objects", ()) if isinstance(item, dict)]
    doors = [item for item in objects if item.get("type") == "door"]
    cameras = [item for item in objects if item.get("type") == "camera"]
    zones = [item for item in objects if item.get("type") == "zone"]
    if not doors:
        raise ValueError("builder scene must contain a doorway")
    if not cameras:
        raise ValueError("builder scene must contain at least one camera")

    door_payload = doors[0]
    door_start = (float(door_payload["x1"]), float(door_payload["z1"]))
    door_end = (float(door_payload["x2"]), float(door_payload["z2"]))
    door_dx = door_end[0] - door_start[0]
    door_dz = door_end[1] - door_start[1]
    door_width = math.hypot(door_dx, door_dz)
    if door_width <= 0.1:
        raise ValueError("builder doorway must be wider than 0.1 m")
    origin = ((door_start[0] + door_end[0]) * 0.5, (door_start[1] + door_end[1]) * 0.5)
    axis_x = (door_dx / door_width, door_dz / door_width)
    axis_y = (-axis_x[1], axis_x[0])

    hall_zone = next((item for item in zones if str(item.get("kind", "")).lower() == "hall"), None)
    inside_zone = next((item for item in zones if str(item.get("kind", "")).lower() == "inside"), None)
    if hall_zone and inside_zone:
        hall_to_inside = (
            float(inside_zone["x"]) - float(hall_zone["x"]),
            float(inside_zone["z"]) - float(hall_zone["z"]),
        )
        if _dot2(hall_to_inside, axis_y) < 0:
            axis_y = (-axis_y[0], -axis_y[1])

    def local_point(x: float, z: float) -> tuple[float, float]:
        relative = (x - origin[0], z - origin[1])
        return _dot2(relative, axis_x), _dot2(relative, axis_y)

    def zone_bounds(zone: dict | None, fallback: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if zone is None:
            return fallback
        half_width = float(zone.get("width", 0.0)) * 0.5
        half_depth = float(zone.get("depth", 0.0)) * 0.5
        corners = [
            local_point(float(zone["x"]) + dx, float(zone["z"]) + dz)
            for dx in (-half_width, half_width)
            for dz in (-half_depth, half_depth)
        ]
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        return min(xs), max(xs), min(ys), max(ys)

    hall_x_min, hall_x_max, hall_y_min, hall_y_max = zone_bounds(hall_zone, (-2.5, 2.5, -2.5, -0.15))
    _, _, inside_y_min, inside_y_max = zone_bounds(inside_zone, (-2.0, 2.0, 0.05, 3.0))
    parsed_cameras: list[SimCamera] = []
    for index, item in enumerate(cameras):
        local_x, local_y = local_point(float(item["x"]), float(item["z"]))
        builder_yaw = math.radians(float(item.get("yaw", 0.0)))
        world_direction = (-math.sin(builder_yaw), -math.cos(builder_yaw))
        local_direction = (_dot2(world_direction, axis_x), _dot2(world_direction, axis_y))
        yaw_deg = math.degrees(math.atan2(-local_direction[0], local_direction[1]))
        role = "inside_facing" if local_direction[1] > 0 else "hall_facing"
        parsed_cameras.append(
            SimCamera(
                camera_id=str(item.get("id", f"camera_{index + 1}")),
                name=str(item.get("name", f"Camera {index + 1}")),
                role=role,
                position=(local_x, local_y, float(item.get("height", 1.35))),
                yaw_deg=yaw_deg,
                pitch_deg=float(item.get("pitch", -6.0)),
                fov_deg=float(item.get("hfov", 88.0)),
                width=int(item.get("width", 1920)),
                height=int(item.get("heightPx", 1080)),
                fps=float(item.get("fps", 60.0)),
            )
        )
    active_id = str(payload.get("activeCameraId") or "")
    active_camera = next((camera for camera in parsed_cameras if camera.camera_id == active_id), parsed_cameras[0])
    inside_extent = max(0.5, inside_y_max)
    hall_near_y = min(-0.05, hall_y_max)
    hall_far_y = min(hall_near_y - 0.25, hall_y_min)
    return SimScene(
        version=int(payload.get("schema_version", 1)),
        room_size=(max(door_width * 2.0, hall_x_max - hall_x_min), max(inside_extent - hall_far_y, 2.0), 2.7),
        door=SimDoor(
            center=(0.0, 0.0, float(door_payload.get("height", 2.2)) * 0.5),
            width=door_width,
            height=float(door_payload.get("height", 2.2)),
            threshold_y=0.0,
        ),
        camera=active_camera,
        cameras=tuple(parsed_cameras),
        source_schema="doorway_scene_builder_v1",
        entry_lane_x=0.0,
        entry_start_y=(hall_far_y + hall_near_y) * 0.5,
        entry_end_y=min(inside_extent - 0.2, max(0.9, inside_y_min + 1.2)),
        entry_commit_y=min(0.35, max(0.18, inside_extent * 0.08)),
        lane_width=min(door_width * 0.75, max(0.55, door_width - 0.35)),
        hall_near_y=hall_near_y,
        hall_far_y=hall_far_y,
        hall_route_half_width=max(abs(hall_x_min), abs(hall_x_max)),
    )


def _dot2(left: tuple[float, float], right: tuple[float, float]) -> float:
    return (left[0] * right[0]) + (left[1] * right[1])


def _path_position(
    scene: SimScene,
    progress: float,
    x_start: float,
    x_end: float,
    y_start: float,
    y_end: float,
    *,
    intended_entry: bool,
    negative_subtype: str | None,
    pause_fraction: float,
    entry_pause_fraction: float,
    linger_fraction: float,
) -> tuple[float, float]:
    if intended_entry:
        if negative_subtype == "pause_then_enter":
            hold_until = min(0.78, entry_pause_fraction + linger_fraction)
            if progress < entry_pause_fraction:
                p = progress / max(entry_pause_fraction, 1e-6)
                return _lerp(x_start, x_end, p), _lerp(y_start, scene.door.threshold_y - 0.18, p)
            if progress < hold_until:
                sway = math.sin(progress * math.tau * 2.0) * 0.025
                return x_end + sway, scene.door.threshold_y - 0.18
            p = (progress - hold_until) / max(1e-6, 1.0 - hold_until)
            bend = math.sin(p * math.pi) * 0.08
            return _lerp(x_end, x_end + bend, p), _lerp(scene.door.threshold_y - 0.18, y_end, p)
        bend = math.sin(progress * math.pi) * (0.1 if negative_subtype == "near_camera_entry" else 0.18)
        return _lerp(x_start, x_end, progress) + bend, _lerp(y_start, y_end, progress)
    threshold = scene.door.threshold_y
    if negative_subtype == "turn_away":
        if progress < 0.58:
            p = progress / 0.58
            return _lerp(x_start, x_end, p), _lerp(y_start, threshold - 0.18, p)
        p = (progress - 0.58) / 0.42
        return _lerp(x_end, x_start + 0.55, p), _lerp(threshold - 0.18, y_start - 0.15, p)
    if negative_subtype in {"walk_past_near", "walk_past_far"}:
        direction = -1.0 if x_start > scene.entry_lane_x else 1.0
        hall_start_x = scene.entry_lane_x - direction * scene.door.width * 2.0
        hall_end_x = scene.entry_lane_x + direction * scene.door.width * 2.1
        if negative_subtype == "walk_past_near":
            camera_front_y = scene.camera.position[1] - 0.28
            hall_y = min(scene.hall_near_y - 0.18, camera_front_y) - abs(math.sin(x_start)) * 0.22
        else:
            hall_y = scene.hall_far_y - abs(math.sin(x_start)) * 0.65
        return _lerp(hall_start_x, hall_end_x, progress), hall_y + math.sin(progress * math.pi) * 0.08
    if negative_subtype == "half_enter_back_out":
        if progress < 0.55:
            p = progress / 0.55
            return _lerp(x_start, x_end, p), _lerp(y_start, threshold + 0.12, p)
        p = (progress - 0.55) / 0.45
        return _lerp(x_end, x_start - 0.2, p), _lerp(threshold + 0.12, threshold - 0.55, p)
    if negative_subtype == "pause_near_threshold":
        if progress < pause_fraction:
            p = progress / pause_fraction
            return _lerp(x_start, x_end, p), _lerp(y_start, threshold - 0.28, p)
        return x_end, threshold - 0.28
    if negative_subtype == "stand_then_leave":
        hold_until = min(0.72, pause_fraction + linger_fraction)
        if progress < pause_fraction:
            p = progress / pause_fraction
            return _lerp(x_start, x_end, p), _lerp(y_start, threshold - 0.16, p)
        if progress < hold_until:
            sway = math.sin(progress * math.tau * 1.7) * 0.035
            return x_end + sway, threshold - 0.16
        p = (progress - hold_until) / max(1e-6, 1.0 - hold_until)
        return _lerp(x_end, x_start + 0.45, p), _lerp(threshold - 0.16, y_start - 0.2, p)
    if negative_subtype == "pass_beside":
        side_sign = 1.0 if scene.entry_lane_x >= 0 else -1.0
        outside_x = side_sign * ((scene.door.width * 0.5) + 0.38)
        # This route approaches beside the opening but cannot continue through
        # the solid wall. After reaching the wall it turns along the hall.
        if progress < 0.58:
            p = progress / 0.58
            return _lerp(x_start, outside_x, p), _lerp(y_start, threshold - 0.10, p)
        p = (progress - 0.58) / 0.42
        return outside_x + (side_sign * scene.door.width * 1.35 * p), threshold - 0.10 - (0.08 * math.sin(p * math.pi))
    if negative_subtype == "edge_clip_no_cross":
        return _lerp(x_start - scene.door.width * 0.8, x_end - scene.door.width * 1.1, progress), _lerp(y_start, threshold - 0.12, progress)
    return _lerp(x_start, x_end, progress), _lerp(y_start, threshold - 0.2, progress)


def _project_body_bbox(scene: SimScene, x: float, y: float, body_width: float, body_height: float) -> tuple[float, float, float, float] | None:
    half_w = body_width / 2.0
    points = [
        (x - half_w, y, 0.0),
        (x + half_w, y, 0.0),
        (x - half_w, y, body_height),
        (x + half_w, y, body_height),
    ]
    projected = [_project_point(scene.camera, point) for point in points]
    visible = [point for point in projected if point is not None]
    if not visible:
        return None
    xs = [point[0] for point in visible]
    ys = [point[1] for point in visible]
    return min(xs), min(ys), max(xs), max(ys)


def _project_point(camera: SimCamera, point: tuple[float, float, float]) -> tuple[float, float] | None:
    px, py, pz = point
    cx, cy, cz = camera.position
    x = px - cx
    y = py - cy
    z = pz - cz
    yaw = math.radians(camera.yaw_deg)
    pitch = math.radians(camera.pitch_deg)
    cos_yaw = math.cos(-yaw)
    sin_yaw = math.sin(-yaw)
    x1 = (x * cos_yaw) - (y * sin_yaw)
    y1 = (x * sin_yaw) + (y * cos_yaw)
    cos_pitch = math.cos(-pitch)
    sin_pitch = math.sin(-pitch)
    y2 = (y1 * cos_pitch) - (z * sin_pitch)
    z2 = (y1 * sin_pitch) + (z * cos_pitch)
    if y2 <= 0.05:
        return None
    f = (camera.height / 2.0) / math.tan(math.radians(camera.fov_deg) / 2.0)
    sx = (camera.width / 2.0) + (x1 * f / y2)
    sy = (camera.height / 2.0) - (z2 * f / y2)
    return sx, sy


def _clip_bbox(bbox: tuple[float, float, float, float], width: int, height: int) -> tuple[tuple[int, int, int, int] | None, float]:
    x1, y1, x2, y2 = bbox
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    cx1 = min(max(x1, 0.0), float(width))
    cy1 = min(max(y1, 0.0), float(height))
    cx2 = min(max(x2, 0.0), float(width))
    cy2 = min(max(y2, 0.0), float(height))
    clipped_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if clipped_area < 16.0 or area <= 0.0:
        return None, 0.0
    return (round(cx1), round(cy1), round(cx2), round(cy2)), clipped_area / area


def _jitter_bbox(rng: random.Random, bbox: tuple[int, int, int, int], jitter_px: float, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    dx1 = rng.gauss(0.0, jitter_px)
    dy1 = rng.gauss(0.0, jitter_px)
    dx2 = rng.gauss(0.0, jitter_px)
    dy2 = rng.gauss(0.0, jitter_px)
    return (
        int(max(0, min(width - 1, round(x1 + dx1)))),
        int(max(0, min(height - 1, round(y1 + dy1)))),
        int(max(1, min(width, round(x2 + dx2)))),
        int(max(1, min(height, round(y2 + dy2)))),
    )


def _features_for_sample(sample: SimSample) -> dict:
    boxes = [frame.bbox_xyxy for frame in sample.frames if frame.bbox_xyxy is not None]
    areas = [((box[2] - box[0]) * (box[3] - box[1])) for box in boxes]
    centers_x = [((box[0] + box[2]) / 2.0) for box in boxes]
    centers_y = [((box[1] + box[3]) / 2.0) for box in boxes]
    first_area = areas[0] if areas else 0.0
    last_area = areas[-1] if areas else 0.0
    return {
        "sample_id": sample.sample_id,
        "label": sample.label,
        "negative_subtype": sample.negative_subtype or "",
        "frames": len(sample.frames),
        "visible_frames": len(boxes),
        "first_area": round(first_area, 3),
        "last_area": round(last_area, 3),
        "max_area": round(max(areas) if areas else 0.0, 3),
        "growth_ratio": round(last_area / max(first_area, 1.0), 4),
        "x_progress": round((centers_x[-1] - centers_x[0]) if len(centers_x) >= 2 else 0.0, 3),
        "y_progress": round((centers_y[-1] - centers_y[0]) if len(centers_y) >= 2 else 0.0, 3),
        "mean_visible_fraction": round(mean([frame.visible_fraction for frame in sample.frames]), 4),
        **sample.params,
    }


def _trim_to_observed_track(frames: list[SimFrame], *, max_tail_missing: int) -> list[SimFrame]:
    visible_indices = [index for index, frame in enumerate(frames) if frame.bbox_xyxy is not None]
    if not visible_indices:
        return []
    start_index = visible_indices[0]
    end_index = min(len(frames) - 1, visible_indices[-1] + max(0, max_tail_missing))
    return frames[start_index : end_index + 1]


def _visible_frame_count(frames: Iterable[SimFrame]) -> int:
    return sum(1 for frame in frames if frame.bbox_xyxy is not None)


def _sample_to_dict(sample: SimSample) -> dict:
    return {
        "sample_id": sample.sample_id,
        "label": sample.label,
        "negative_subtype": sample.negative_subtype,
        "params": sample.params,
        "frames": [asdict(frame) for frame in sample.frames],
    }


def _tuple3(value: object, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return float(value[0]), float(value[1]), float(value[2])
    return fallback


def _lerp(a: float, b: float, t: float) -> float:
    return a + ((b - a) * t)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _ease_in_out(t: float) -> float:
    return t * t * (3.0 - (2.0 * t))
