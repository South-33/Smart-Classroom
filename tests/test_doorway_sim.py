from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from smartcampus.doorway_sim import (
    SimConfig,
    SimCamera,
    _project_point,
    default_scene,
    generate_paired_episodes,
    generate_samples,
    load_scene,
    scene_from_dict,
    write_dataset,
)


def test_scene_from_dict_accepts_exported_shape() -> None:
    scene = scene_from_dict(
        {
            "version": 1,
            "room_size": [4, 5, 2.8],
            "door": {"center": [0, 0, 1.05], "width": 1.4, "height": 2.1, "threshold_y": 0},
            "camera": {"position": [-0.6, -1.4, 1.35], "yaw_deg": 10, "pitch_deg": -5, "fov_deg": 70, "width": 960, "height": 540, "fps": 25},
            "entry_lane_x": 0.1,
            "entry_start_y": -2,
            "entry_end_y": 1,
            "lane_width": 0.8,
        }
    )

    assert scene.camera.width == 960
    assert scene.door.width == 1.4
    assert scene.entry_lane_x == 0.1


def test_scene_from_dict_converts_builder_geometry_and_both_real_cameras() -> None:
    scene = scene_from_dict(
        {
            "schema_version": 1,
            "activeCameraId": "outside-camera",
            "objects": [
                {"id": "door", "type": "door", "x1": -1.5, "z1": -2.4, "x2": -0.05, "z2": -2.4, "height": 2.2},
                {
                    "id": "inside-camera", "type": "camera", "name": "Camera 1", "x": -1.55, "z": -2.35,
                    "height": 1.35, "yaw": -140.710593, "pitch": -6, "hfov": 88,
                    "width": 1920, "heightPx": 1080, "fps": 60,
                },
                {
                    "id": "outside-camera", "type": "camera", "name": "Camera 2", "x": -1.5, "z": -2.4,
                    "height": 1.35, "yaw": -23.198591, "pitch": -6, "hfov": 88,
                    "width": 1920, "heightPx": 1080, "fps": 60,
                },
                {"id": "hall", "type": "zone", "kind": "hall", "x": 0.65, "z": -3.4, "width": 11.1, "depth": 1.6},
                {"id": "inside", "type": "zone", "kind": "inside", "x": 2.0, "z": 1.075, "width": 7.6, "depth": 6.75},
            ],
        }
    )

    assert scene.source_schema == "doorway_scene_builder_v1"
    assert math.isclose(scene.door.width, 1.45)
    assert scene.camera.camera_id == "outside-camera"
    assert {camera.role for camera in scene.cameras} == {"hall_facing", "inside_facing"}
    assert all((camera.width, camera.height, camera.fov_deg, camera.fps) == (1920, 1080, 88.0, 60.0) for camera in scene.cameras)
    assert scene.hall_far_y < scene.hall_near_y < 0 < scene.entry_commit_y < scene.entry_end_y


def test_builder_scene_samples_both_cameras_and_low_fps_cadences() -> None:
    payload = {
        "schema_version": 1,
        "objects": [
            {"type": "door", "x1": -0.7, "z1": 0, "x2": 0.7, "z2": 0, "height": 2.2},
            {"id": "cam-in", "type": "camera", "name": "Inside", "x": -0.65, "z": 0, "height": 1.35, "yaw": 180, "pitch": -6, "hfov": 88, "width": 1920, "heightPx": 1080, "fps": 60},
            {"id": "cam-out", "type": "camera", "name": "Outside", "x": -0.65, "z": 0, "height": 1.35, "yaw": 0, "pitch": -6, "hfov": 88, "width": 1920, "heightPx": 1080, "fps": 60},
            {"type": "zone", "kind": "hall", "x": 0, "z": -1.4, "width": 5, "depth": 2.4},
            {"type": "zone", "kind": "inside", "x": 0, "z": 2, "width": 5, "depth": 4},
        ],
    }
    samples = generate_samples(
        scene_from_dict(payload),
        SimConfig(
            count=180,
            seed=44,
            observation_fps=(5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0),
            camera_yaw_jitter_deg=0,
            camera_pitch_jitter_deg=0,
            camera_height_jitter_m=0,
            terminal_x_jitter_m=0,
        ),
    )

    assert {sample.params["camera_slot"] for sample in samples} == {"cam-in", "cam-out"}
    assert {sample.params["fps"] for sample in samples} == {5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0}
    assert {sample.params["camera_profile"] for sample in samples} == {"arducam_b0497_1080p60", "elp_16mp_1080p30"}
    assert {sample.params["native_camera_fps"] for sample in samples} == {30.0, 60.0}
    assert {(sample.params["frame_width"], sample.params["frame_height"], sample.params["fov_deg"]) for sample in samples} == {
        (1920, 1080, 88.0),
        (2320, 1744, 80.0),
    }
    assert any(
        sample.label == "entry" and sample.params["camera_slot"] == "cam-out" and sample.params["hall_camera_provisional"]
        for sample in samples
    )


def test_paired_episodes_share_world_route_across_camera_views() -> None:
    payload = {
        "schema_version": 1,
        "objects": [
            {"type": "door", "x1": -0.7, "z1": 0, "x2": 0.7, "z2": 0, "height": 2.2},
            {"id": "cam-in", "type": "camera", "x": -0.65, "z": 0, "height": 1.35, "yaw": 180, "pitch": -6, "hfov": 88, "width": 1920, "heightPx": 1080, "fps": 60},
            {"id": "cam-out", "type": "camera", "x": -0.65, "z": 0, "height": 1.35, "yaw": 0, "pitch": -6, "hfov": 88, "width": 1920, "heightPx": 1080, "fps": 60},
            {"type": "zone", "kind": "hall", "x": 0, "z": -1.4, "width": 5, "depth": 2.4},
            {"type": "zone", "kind": "inside", "x": 0, "z": 2, "width": 5, "depth": 4},
        ],
    }
    episodes = generate_paired_episodes(
        scene_from_dict(payload),
        SimConfig(count=40, seed=91, camera_yaw_jitter_deg=0, camera_pitch_jitter_deg=0, camera_height_jitter_m=0),
    )

    assert {episode.label for episode in episodes} == {"entry", "not_entry"}
    assert all(
        episode.outside_sample.params["paired_route_seed"] == episode.inside_sample.params["paired_route_seed"]
        for episode in episodes
    )
    assert all(episode.outside_sample.params["camera_profile"] == "arducam_b0497_1080p60" for episode in episodes)
    assert all(episode.inside_sample.params["camera_profile"] == "elp_16mp_1080p30" for episode in episodes)
    assert all(episode.inside_sample.label == "entry" for episode in episodes if episode.label == "entry")


def test_generate_samples_is_deterministic_by_seed() -> None:
    scene = default_scene()
    config = SimConfig(count=8, seed=22)

    first = generate_samples(scene, config)
    second = generate_samples(scene, config)

    assert json.dumps([sample.sample_id for sample in first]) == json.dumps([sample.sample_id for sample in second])
    assert first[0].frames[0].bbox_xyxy == second[0].frames[0].bbox_xyxy


def test_generator_includes_entry_and_hard_negatives() -> None:
    scene = load_scene(Path("configs/doorway_scene.json"))
    entry_samples = generate_samples(
        scene,
        SimConfig(count=120, seed=3, entry_fraction=1.0, camera_roles=("hall_facing",)),
    )
    samples = generate_samples(
        scene,
        SimConfig(count=240, seed=3, entry_fraction=0.0, camera_roles=("hall_facing",)),
    )
    all_samples = entry_samples + samples
    labels = {sample.label for sample in all_samples}
    negative_subtypes = {sample.negative_subtype for sample in samples if sample.negative_subtype}

    assert labels == {"entry", "not_entry"}
    assert {"turn_away", "half_enter_back_out", "pause_near_threshold", "pass_beside"} <= negative_subtypes
    assert "track_loss_before_commit" in negative_subtypes
    lost_tracks = [sample for sample in samples if sample.negative_subtype == "track_loss_before_commit"]
    assert lost_tracks
    assert {sample.params["motion_label"] for sample in lost_tracks} == {"outside_unknown"}
    assert any(any(frame.bbox_xyxy is not None for frame in sample.frames) for sample in all_samples)
    assert all(
        bool(sample.params.get("hall_camera_provisional"))
        or int(sample.params["visible_after_commit_count"]) >= int(sample.params["min_observable_commit_frames"])
        for sample in entry_samples
        if sample.label == "entry"
    )


def test_generator_honors_exact_class_target_and_covers_queued_entry() -> None:
    samples = generate_samples(
        load_scene(Path("configs/doorway_scene.json")),
        SimConfig(count=160, seed=271, entry_fraction=0.45, camera_roles=("inside_facing",)),
    )

    assert sum(sample.label == "entry" for sample in samples) == 72
    assert sum(sample.label == "not_entry" for sample in samples) == 88
    assert "queued_entry" in {sample.params["path_type"] for sample in samples}
    retreat_types = {
        "shallow_enter_back_out",
        "half_enter_back_out",
        "deep_enter_back_out",
        "enter_pause_retreat",
    }
    observed_retreat_types = {
        sample.negative_subtype for sample in samples if sample.negative_subtype in retreat_types
    }
    assert len(observed_retreat_types) >= 2
    assert "inside_toward_door" in {sample.params["motion_label"] for sample in samples}


def test_projection_uses_camera_horizontal_fov() -> None:
    camera = SimCamera(position=(0.0, 0.0, 1.0), yaw_deg=0.0, pitch_deg=0.0, fov_deg=90.0, width=1920, height=1080)

    projected = _project_point(camera, (1.0, 1.0, 1.0))

    assert projected is not None
    assert projected[0] == pytest.approx(1920.0)
    assert projected[1] == pytest.approx(540.0)


def test_generator_samples_real_camera_profiles_and_terminal_sides() -> None:
    samples = generate_samples(
        default_scene(),
        SimConfig(
            count=90,
            seed=31,
            entry_fraction=0.0,
            camera_profiles=("arducam_b0497_1080p60", "elp_16mp_1080p30", "arducam_b0497_720p90"),
            camera_slots=("A", "B"),
            observation_fps=(),
            forced_tail_dropout_rate=0.0,
            reject_unobservable_entries=False,
        ),
    )

    profiles = {sample.params["camera_profile"] for sample in samples}
    slots = {sample.params["camera_slot"] for sample in samples}
    widths = {sample.params["frame_width"] for sample in samples}
    fps_values = {sample.params["fps"] for sample in samples}
    path_types = {sample.params["path_type"] for sample in samples}

    assert {"arducam_b0497_1080p60", "elp_16mp_1080p30", "arducam_b0497_720p90"} <= profiles
    assert slots == {"A", "B"}
    assert widths == {1280, 1920, 2320}
    assert {30.0, 60.0, 90.0} <= fps_values
    assert {"walk_past_near", "walk_past_far", "stand_then_leave"} <= path_types


def test_write_dataset_outputs_report_and_features(tmp_path) -> None:
    scene = default_scene()
    samples = generate_samples(scene, SimConfig(count=12, seed=5))

    report = write_dataset(scene, samples, tmp_path)

    assert report["sample_count"] == 12
    assert (tmp_path / "samples.jsonl").exists()
    assert (tmp_path / "features.csv").exists()
    assert (tmp_path / "report.json").exists()
    assert report["camera_profile_counts"]
    assert report["camera_slot_counts"]
    assert report["path_type_counts"]
