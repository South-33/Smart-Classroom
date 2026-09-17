from __future__ import annotations

import math
from pathlib import Path

from pipeline.validation.experiments.passage_research.crowded_harness import (
    CrowdedWorld,
    generate_crowded_detection_stream,
)
from pipeline.validation.experiments.passage_research.physical_harness import (
    Actor,
    Scene,
    _tracker_args,
    installed_research_cameras,
)
from pipeline.validation.experiments.passage_research.synthetic_track_sequences import (
    COCO_KEYPOINT_NAMES,
    SUCCESSOR_CAMERA_PITCH_ENVELOPE_DEG,
    SyntheticCadenceProfile,
    SyntheticPoseObserver,
    assert_runtime_boundary,
    runtime_track_observations,
    successor_camera_pitch_variants,
)


def _world() -> CrowdedWorld:
    return CrowdedWorld(
        world_id="unit-pose-track-sequence",
        split="unit",
        seed=917,
        pattern="ordinary",  # type: ignore[arg-type]
        actors=(
            Actor(
                actor_id="actor-1",
                scenario="entry",
                x=2.35,
                height=1.74,
                start_ms=200.0,
                end_ms=3_800.0,
            ),
        ),
    )


def test_synthetic_pose_observer_is_deterministic_and_has_real_landmarks() -> None:
    world = _world()
    cameras = installed_research_cameras()
    first = SyntheticPoseObserver(world, cameras=cameras)
    second = SyntheticPoseObserver(world, cameras=cameras)
    bbox = (700.0, 250.0, 1040.0, 1030.0)

    first_sequence = [
        first.observe(
            role="outside",
            actor_id="actor-1",
            timestamp_ms=800.0 + index * 33.0,
            bbox=bbox,
        )
        for index in range(20)
    ]
    second_sequence = [
        second.observe(
            role="outside",
            actor_id="actor-1",
            timestamp_ms=800.0 + index * 33.0,
            bbox=bbox,
        )
        for index in range(20)
    ]

    assert first_sequence == second_sequence
    assert all(len(pose) == len(COCO_KEYPOINT_NAMES) for pose in first_sequence)
    assert any(point[2] > 0.0 for pose in first_sequence for point in pose)
    assert all(0.0 <= point[2] <= 1.0 for pose in first_sequence for point in pose)


def test_successor_camera_pitch_uncertainty_is_deterministic_and_nonlevel() -> None:
    cameras = installed_research_cameras()
    first = successor_camera_pitch_variants(cameras, world_seed=917)
    second = successor_camera_pitch_variants(cameras, world_seed=917)

    assert first == second
    assert any(abs(camera.forward[2]) > 1e-6 for camera in first.values())
    for role, camera in first.items():
        low, high = SUCCESSOR_CAMERA_PITCH_ENVELOPE_DEG[role]
        pitch = math.degrees(math.asin(camera.forward[2]))
        assert low <= pitch <= high
        assert "uncalibrated" in camera.hfov_source


def test_successor_runtime_observations_keep_pose_but_strip_actor_identity() -> None:
    world = _world()
    cameras = installed_research_cameras()
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=30.0,
    )

    first_observations, first_labels = runtime_track_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml")),
    )
    second_observations, second_labels = runtime_track_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml")),
    )

    assert first_observations
    assert first_observations == second_observations
    assert first_labels == second_labels
    assert_runtime_boundary(first_observations)
    assert len(first_observations) == len(first_labels)
    assert all("actor_id" not in observation for observation in first_observations)
    assert all("actor_id" in label for label in first_labels)
    assert any(
        point[2] > 0.0
        for observation in first_observations
        for point in observation["pose_keypoints"]
    )

    runtime_keys = {
        (
            observation["slot_id"],
            observation["local_track_id"],
            observation["frame_index"],
        )
        for observation in first_observations
    }
    label_keys = {
        (label["slot_id"], label["local_track_id"], label["frame_index"])
        for label in first_labels
    }
    assert runtime_keys == label_keys


def test_successor_cadence_stress_happens_before_sfsort_and_keeps_real_time() -> None:
    world = _world()
    cameras = installed_research_cameras()
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=30.0,
    )
    profile = SyntheticCadenceProfile(
        gap_start_probability=1.0,
        gap_min_ms=250.0,
        gap_max_ms=250.0,
    )

    baseline_observations, _baseline_labels = runtime_track_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml")),
    )
    first_observations, first_labels = runtime_track_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml")),
        cadence_profile=profile,
    )
    second_observations, second_labels = runtime_track_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml")),
        cadence_profile=profile,
    )

    assert first_observations
    assert first_observations == second_observations
    assert first_labels == second_labels
    assert len(first_observations) < len(baseline_observations)
    assert all(
        observation["frame_index"] == label["frame_index"]
        and observation["local_track_id"] == label["local_track_id"]
        for observation, label in zip(first_observations, first_labels, strict=True)
    )
    by_slot: dict[str, list[dict[str, object]]] = {}
    for observation in first_observations:
        by_slot.setdefault(str(observation["slot_id"]), []).append(observation)
    assert any(
        int(right["frame_index"]) - int(left["frame_index"]) > 1
        and float(right["timestamp_ms"]) - float(left["timestamp_ms"]) >= 200.0
        for rows in by_slot.values()
        for left, right in zip(rows, rows[1:])
    )
