from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.worlds import Actor
from pipeline.runtime.types import PersonTrack


def test_active_render_spec_uses_current_camera_profile(tmp_path: Path) -> None:
    spec = rendered.build_render_spec(
        output_dir=tmp_path,
        direction="entry",
        fps=15.0,
        duration_seconds=3.2,
        width=640,
        height=360,
        route_x_m=2.9,
        clip="Walk_Loop",
    )
    assert spec["start_y_m"] < 0.0
    assert spec["cameras"]["inside"]["slot_id"] == "A"
    assert spec["cameras"]["outside"]["slot_id"] == "B"
    assert spec["cameras"]["inside"]["hfov_deg"] == 120.0
    assert spec["cameras"]["outside"]["hfov_deg"] == 88.0
    assert spec["cameras"]["inside"]["forward"][1] > 0.0
    assert spec["cameras"]["outside"]["forward"][1] < 0.0
    assert spec["render_environment"] == {
        "hall_opposite_wall": "photo_parapet_assumption",
        "hall_parapet_height_m": 1.05,
        "exterior_backdrop_rgb": [0.68, 0.74, 0.82],
        "source": (
            "supplied doorway photo; parapet height and exterior photometry "
            "are qualitative, not measured calibration"
        ),
    }


def test_sampled_actor_trajectory_uses_owned_path_and_holds_only_tail() -> None:
    actor = Actor(
        actor_id="render-trajectory",
        scenario="inside_camera_approach_then_exit_left",
        x=2.92,
        height=1.75,
        start_ms=200.0,
        end_ms=2_200.0,
        near_y_m=0.36,
        sweep_width_m=0.8,
        sweep_depth_m=0.1,
        retreat_x_m=0.42,
        retreat_y_m=0.72,
        exit_crossing_offset_x_m=0.14,
    )

    trajectory = rendered.sampled_actor_trajectory(
        actor,
        fps=10.0,
        post_actor_tail_ms=800.0,
    )

    assert trajectory["source"] == "pipeline.passage.training.worlds.actor_state"
    assert trajectory["animation_phase_source"] == "path_distance_m"
    assert trajectory["duration_seconds"] == pytest.approx(2.8)
    assert len(trajectory["samples"]) == 29
    assert trajectory["samples"][0]["held_after_actor_end"] is False
    assert trajectory["samples"][20]["held_after_actor_end"] is False
    assert trajectory["samples"][21]["held_after_actor_end"] is True
    assert trajectory["samples"][0]["actor_present"] is True
    assert trajectory["samples"][20]["actor_present"] is True
    assert trajectory["samples"][21]["actor_present"] is False
    assert trajectory["samples"][-1]["actor_present"] is False
    assert trajectory["samples"][-1]["position_m"] == trajectory["samples"][20]["position_m"]
    assert trajectory["samples"][0]["position_m"][1] > 0.0
    assert trajectory["samples"][17]["position_m"][1] > 0.0
    assert trajectory["samples"][18]["position_m"][1] < 0.0
    assert trajectory["samples"][20]["position_m"][1] < 0.0
    distances = [row["path_distance_m"] for row in trajectory["samples"]]
    assert distances[0] == 0.0
    assert distances[20] > 0.0
    assert distances == sorted(distances)
    assert distances[-1] == distances[20]


def test_sampled_actor_trajectory_on_shared_clock_hides_outside_lifetime() -> None:
    actor = Actor(
        actor_id="shared-clock",
        scenario="entry",
        x=2.3,
        height=1.72,
        start_ms=1_000.0,
        end_ms=2_000.0,
    )

    trajectory = rendered.sampled_actor_trajectory_on_clock(
        actor,
        fps=10.0,
        duration_seconds=3.0,
    )

    assert len(trajectory["samples"]) == 31
    assert trajectory["samples"][0]["world_timestamp_ms"] == 0.0
    assert trajectory["samples"][0]["actor_timestamp_ms"] == 1_000.0
    assert trajectory["samples"][0]["actor_present"] is False
    assert trajectory["samples"][9]["actor_present"] is False
    assert trajectory["samples"][10]["actor_present"] is True
    assert trajectory["samples"][20]["actor_present"] is True
    assert trajectory["samples"][21]["actor_present"] is False
    assert trajectory["samples"][21]["held_after_actor_end"] is True
    distances = [row["path_distance_m"] for row in trajectory["samples"]]
    assert distances[9] == 0.0
    assert distances[20] > 0.0
    assert distances[-1] == distances[20]


def test_sampled_goal_walk_hold_heading_does_not_leak_tail_direction() -> None:
    shared_prefix = (
        (0.0, 0.0, 1.0),
        (0.4, 0.0, 1.0),
        (0.7, 1.0, 1.0),
    )
    positive = Actor(
        actor_id="positive",
        scenario="goal_walk",
        x=0.0,
        height=1.72,
        start_ms=0.0,
        end_ms=1_000.0,
        floor_trajectory=(*shared_prefix, (1.0, 1.0, 0.0)),
    )
    control = Actor(
        actor_id="control",
        scenario="goal_walk",
        x=0.0,
        height=1.72,
        start_ms=0.0,
        end_ms=1_000.0,
        floor_trajectory=(*shared_prefix, (1.0, 2.0, 1.0)),
    )

    positive_rows = rendered.sampled_actor_trajectory_on_clock(
        positive,
        fps=10.0,
        duration_seconds=1.0,
    )["samples"]
    control_rows = rendered.sampled_actor_trajectory_on_clock(
        control,
        fps=10.0,
        duration_seconds=1.0,
    )["samples"]

    assert positive_rows[0]["heading_xy"] == [1.0, 0.0]
    assert control_rows[0]["heading_xy"] == [1.0, 0.0]
    assert [row["heading_xy"] for row in positive_rows[:7]] == [
        row["heading_xy"] for row in control_rows[:7]
    ]


def test_render_spec_accepts_source_clock_aligned_owned_trajectory(tmp_path: Path) -> None:
    actor = Actor(
        actor_id="render-trajectory",
        scenario="inside_camera_approach_then_exit_left",
        x=2.92,
        height=1.75,
        start_ms=200.0,
        end_ms=1_200.0,
    )
    trajectory = rendered.sampled_actor_trajectory(
        actor,
        fps=10.0,
        post_actor_tail_ms=800.0,
    )
    spec = rendered.build_render_spec(
        output_dir=tmp_path,
        direction="exit",
        fps=10.0,
        duration_seconds=trajectory["duration_seconds"],
        width=640,
        height=360,
        route_x_m=2.9,
        clip="Walk_Loop",
        trajectory=trajectory,
    )

    assert spec["trajectory"]["scenario"] == "inside_camera_approach_then_exit_left"
    assert spec["trajectory"]["animation_phase_source"] == "path_distance_m"
    assert len(spec["trajectory"]["samples"]) == 19
    assert spec["trajectory"]["samples"][-1]["actor_present"] is False
    bad = dict(trajectory)
    bad["samples"] = list(trajectory["samples"][:-1])
    with pytest.raises(ValueError, match="trajectory must contain"):
        rendered.build_render_spec(
            output_dir=tmp_path,
            direction="exit",
            fps=10.0,
            duration_seconds=trajectory["duration_seconds"],
            width=640,
            height=360,
            route_x_m=2.9,
            clip="Walk_Loop",
            trajectory=bad,
        )

    bad_distance = dict(trajectory)
    bad_distance["samples"] = [
        dict(row) for row in trajectory["samples"]
    ]
    bad_distance["samples"][4]["path_distance_m"] = (
        bad_distance["samples"][3]["path_distance_m"] - 0.1
    )
    with pytest.raises(ValueError, match="path_distance_m must be monotone"):
        rendered.build_render_spec(
            output_dir=tmp_path,
            direction="exit",
            fps=10.0,
            duration_seconds=trajectory["duration_seconds"],
            width=640,
            height=360,
            route_x_m=2.9,
            clip="Walk_Loop",
            trajectory=bad_distance,
        )


def test_render_spec_binds_explicit_animation_asset(tmp_path: Path) -> None:
    actor_glb = tmp_path / "actor.glb"
    actor_glb.write_bytes(b"diagnostic actor")

    spec = rendered.build_render_spec(
        output_dir=tmp_path / "output",
        direction="exit",
        fps=15.0,
        duration_seconds=3.2,
        width=640,
        height=360,
        route_x_m=2.9,
        clip="Walk_Loop",
        animation_glb=actor_glb,
    )

    assert spec["animation_glb"] == str(actor_glb.resolve())
    with pytest.raises(FileNotFoundError):
        rendered.build_render_spec(
            output_dir=tmp_path / "missing-output",
            direction="exit",
            fps=15.0,
            duration_seconds=3.2,
            width=640,
            height=360,
            route_x_m=2.9,
            clip="Walk_Loop",
            animation_glb=tmp_path / "missing.glb",
        )


def test_render_spec_binds_optional_actor_height(tmp_path: Path) -> None:
    spec = rendered.build_render_spec(
        output_dir=tmp_path,
        direction="exit",
        fps=15.0,
        duration_seconds=3.2,
        width=640,
        height=360,
        route_x_m=2.9,
        clip="Walk_Loop",
        actor_height_m=1.63,
    )

    assert spec["actor_height_m"] == 1.63


def test_owned_actor_render_spec_binds_path_height_and_lifetime(tmp_path: Path) -> None:
    actor = Actor(
        actor_id="owned-render",
        scenario="inside_camera_approach_then_exit_left",
        x=2.73,
        height=1.81,
        start_ms=250.0,
        end_ms=1_250.0,
    )

    spec = rendered.build_owned_actor_render_spec(
        output_dir=tmp_path,
        actor=actor,
        direction="exit",
        fps=10.0,
        width=640,
        height=360,
        clip="Walk_Loop",
        post_actor_tail_ms=800.0,
    )

    assert spec["route_x_m"] == pytest.approx(actor.x)
    assert spec["actor_height_m"] == pytest.approx(actor.height)
    assert spec["duration_seconds"] == pytest.approx(1.8)
    assert spec["trajectory"]["world_actor_id"] == actor.actor_id
    assert spec["trajectory"]["actor_start_ms"] == pytest.approx(actor.start_ms)
    assert spec["trajectory"]["actor_end_ms"] == pytest.approx(actor.end_ms)
    assert spec["trajectory"]["samples"][10]["actor_present"] is True
    assert spec["trajectory"]["samples"][11]["actor_present"] is False
    assert spec["trajectory"]["samples"][-1]["actor_present"] is False


def test_owned_world_render_spec_binds_multiple_actors_to_one_clock(tmp_path: Path) -> None:
    actor_glb = tmp_path / "actor.glb"
    actor_glb.write_bytes(b"diagnostic actor")
    actors = (
        Actor(
            actor_id="world-entry",
            scenario="entry",
            x=2.1,
            height=1.68,
            start_ms=500.0,
            end_ms=2_000.0,
        ),
        Actor(
            actor_id="world-exit",
            scenario="exit",
            x=2.6,
            height=1.84,
            start_ms=1_000.0,
            end_ms=2_500.0,
        ),
    )

    spec = rendered.build_owned_world_render_spec(
        output_dir=tmp_path / "world",
        actors=actors,
        fps=10.0,
        width=640,
        height=360,
        clip="Walk_Loop",
        animation_phase_seed=12345,
        animation_glb=actor_glb,
        post_world_tail_ms=800.0,
    )

    assert spec["schema_version"] == 2
    assert spec["direction"] == "mixed"
    assert spec["animation_phase_seed"] == 12345
    assert spec["duration_seconds"] == pytest.approx(3.3)
    assert [row["actor_id"] for row in spec["actors"]] == ["world-entry", "world-exit"]
    offsets = [row["animation_phase_offset_fraction"] for row in spec["actors"]]
    assert all(0.0 <= value < 1.0 for value in offsets)
    assert len(set(offsets)) == 2
    assert {len(row["trajectory"]["samples"]) for row in spec["actors"]} == {34}
    assert spec["actors"][0]["trajectory"]["samples"][0]["actor_present"] is False
    assert spec["actors"][0]["trajectory"]["samples"][5]["actor_present"] is True
    assert spec["actors"][1]["trajectory"]["samples"][9]["actor_present"] is False
    assert spec["actors"][1]["trajectory"]["samples"][10]["actor_present"] is True
    assert spec["actors"][1]["trajectory"]["samples"][26]["actor_present"] is False


def test_owned_world_render_spec_slice_preserves_world_clock_and_phase(tmp_path: Path) -> None:
    actor_glb = tmp_path / "actor.glb"
    actor_glb.write_bytes(b"diagnostic actor")
    actors = (
        Actor("world-entry", "entry", 2.1, 1.68, start_ms=500.0, end_ms=2_000.0),
        Actor("world-exit", "exit", 2.6, 1.84, start_ms=1_000.0, end_ms=2_500.0),
    )
    full = rendered.build_owned_world_render_spec(
        output_dir=tmp_path / "world",
        actors=actors,
        fps=10.0,
        width=640,
        height=360,
        clip="Walk_Loop",
        animation_phase_seed=12345,
        animation_glb=actor_glb,
        post_world_tail_ms=800.0,
    )

    sliced = rendered.slice_owned_world_render_spec(
        full,
        output_dir=tmp_path / "window",
        world_start_ms=950.0,
        world_end_ms=1_760.0,
        width=1920,
        height=1080,
    )

    assert sliced["width"] == 1920
    assert sliced["height"] == 1080
    assert sliced["duration_seconds"] == pytest.approx(0.9)
    assert sliced["diagnostic_window"]["world_source_frame_first"] == 9
    assert sliced["diagnostic_window"]["world_source_frame_last"] == 18
    assert sliced["diagnostic_window"]["world_clock_start_ms"] == pytest.approx(900.0)
    assert sliced["diagnostic_window"]["world_clock_end_ms"] == pytest.approx(1_800.0)
    assert [row["animation_phase_offset_fraction"] for row in sliced["actors"]] == [
        row["animation_phase_offset_fraction"] for row in full["actors"]
    ]
    for full_actor, sliced_actor in zip(full["actors"], sliced["actors"], strict=True):
        samples = sliced_actor["trajectory"]["samples"]
        assert len(samples) == 10
        assert samples[0]["source_frame"] == 0
        assert samples[0]["world_source_frame"] == 9
        assert samples[0]["timestamp_ms"] == pytest.approx(0.0)
        assert samples[0]["world_timestamp_ms"] == pytest.approx(900.0)
        assert samples[-1]["world_source_frame"] == 18
        assert samples[-1]["timestamp_ms"] == pytest.approx(900.0)
        assert samples[-1]["world_timestamp_ms"] == pytest.approx(1_800.0)
        assert samples[0]["path_distance_m"] == pytest.approx(
            full_actor["trajectory"]["samples"][9]["path_distance_m"]
        )


def test_owned_world_render_spec_rejects_duplicate_actor_ids(tmp_path: Path) -> None:
    actor_glb = tmp_path / "actor.glb"
    actor_glb.write_bytes(b"diagnostic actor")
    actors = (
        Actor("duplicate", "entry", 2.1, 1.7),
        Actor("duplicate", "exit", 2.5, 1.8),
    )
    with pytest.raises(ValueError, match="unique actor IDs"):
        rendered.build_owned_world_render_spec(
            output_dir=tmp_path / "world",
            actors=actors,
            fps=10.0,
            width=640,
            height=360,
            clip="Walk_Loop",
            animation_phase_seed=12345,
            animation_glb=actor_glb,
        )


@pytest.mark.parametrize("actor_height_m", (0.0, 3.1, float("nan"), float("inf")))
def test_render_spec_rejects_invalid_actor_height(
    tmp_path: Path,
    actor_height_m: float,
) -> None:
    with pytest.raises(ValueError, match="actor height"):
        rendered.build_render_spec(
            output_dir=tmp_path,
            direction="exit",
            fps=15.0,
            duration_seconds=3.2,
            width=640,
            height=360,
            route_x_m=2.9,
            clip="Walk_Loop",
            actor_height_m=actor_height_m,
        )


def test_rendered_frame_set_sha256_binds_decoded_pixels_in_frame_role_order(tmp_path: Path) -> None:
    inside = tmp_path / "inside-0000.png"
    outside = tmp_path / "outside-0001.png"
    inside_pixels = np.zeros((4, 5, 3), dtype=np.uint8)
    inside_pixels[:, :, 1] = 127
    outside_pixels = np.zeros((3, 6, 3), dtype=np.uint8)
    outside_pixels[:, :, 2] = 211
    assert cv2.imwrite(str(inside), inside_pixels, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    assert cv2.imwrite(str(outside), outside_pixels, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    manifest = {
        "images": [
            {"role": "outside", "source_frame": 1, "path": outside.name},
            {"role": "inside", "source_frame": 0, "path": inside.name},
        ]
    }

    def pixel_digest(image: np.ndarray) -> str:
        digest = hashlib.sha256()
        digest.update(
            f"{image.shape[0]}x{image.shape[1]}x{image.shape[2]}:{image.dtype}\n".encode("ascii")
        )
        digest.update(image.tobytes(order="C"))
        return digest.hexdigest()

    expected = hashlib.sha256(
        (
            f"0:inside:{pixel_digest(inside_pixels)}\n"
            f"1:outside:{pixel_digest(outside_pixels)}\n"
        ).encode("utf-8")
    ).hexdigest()
    first = rendered.rendered_frame_set_sha256(tmp_path, manifest)
    assert first == expected

    # Re-encoding the same pixels must not change the source binding.
    assert cv2.imwrite(str(inside), inside_pixels, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    assert cv2.imwrite(str(outside), outside_pixels, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    assert rendered.rendered_frame_set_sha256(tmp_path, manifest) == first


def test_physical_crossing_interpolates_rendered_root_clock() -> None:
    manifest = {
        "samples": [
            {"source_frame": 0, "timestamp_ms": 0.0, "root_m": [2.9, -0.2, 0.0]},
            {"source_frame": 1, "timestamp_ms": 100.0, "root_m": [2.9, 0.3, 0.0]},
        ]
    }
    crossing = rendered.physical_crossing(manifest, "entry")
    assert crossing == {
        "direction": "entry",
        "timestamp_ms": 40.0,
        "before_frame": 0,
        "after_frame": 1,
    }
    with pytest.raises(RuntimeError, match="did not cross"):
        rendered.physical_crossing(manifest, "exit")


def test_passage_evaluation_coverage_marks_short_tail_diagnostic_only() -> None:
    truth = {"timestamp_ms": 1384.615725}
    short = rendered.passage_evaluation_coverage(
        {"duration_seconds": 1.6},
        truth,
    )
    complete = rendered.passage_evaluation_coverage(
        {"duration_seconds": 3.2},
        truth,
    )

    assert short["post_crossing_ms"] == pytest.approx(215.384275)
    assert short["minimum_post_crossing_ms"] == 750.0
    assert short["decision_tail_complete"] is False
    assert complete["decision_tail_complete"] is True


def test_perception_handoff_summary_reports_track_and_detection_gap() -> None:
    summary = rendered.perception_handoff_summary(
        {
            "roles": {
                "inside": {
                    "tracked_frames": [0, 1, 2],
                    "detected_frames": [0, 1, 2, 3],
                },
                "outside": {
                    "tracked_frames": [5, 6],
                    "detected_frames": [4, 5, 6],
                },
            }
        },
        {"direction": "exit", "timestamp_ms": 250.0},
        fps=10.0,
    )

    assert summary == {
        "source_role": "inside",
        "destination_role": "outside",
        "source_last_track_ms": 200.0,
        "destination_first_track_ms": 500.0,
        "track_gap_ms": 300.0,
        "source_last_track_from_crossing_ms": -50.0,
        "destination_first_track_from_crossing_ms": 250.0,
        "source_last_detection_ms": 300.0,
        "destination_first_detection_ms": 400.0,
        "detection_gap_ms": 100.0,
        "destination_track_formed": True,
    }


def test_perception_endpoint_summary_reports_edge_fragment_shape() -> None:
    tape = rendered.RuntimeTape(
        observations=(
            {
                "slot_id": "A",
                "camera_role": "inside",
                "local_track_id": 7,
                "timestamp_ms": 100.0,
                "frame_index": 1,
                "bbox": [10, 100, 210, 900],
                "frame_size": [1920, 1080],
                "detection_confidence": 0.8,
                "association": {},
                "pose_keypoints": [[20.0, 200.0, 0.9]] * 17,
            },
            {
                "slot_id": "A",
                "camera_role": "inside",
                "local_track_id": 7,
                "timestamp_ms": 200.0,
                "frame_index": 2,
                "bbox": [0, 676, 39, 963],
                "frame_size": [1920, 1080],
                "detection_confidence": 0.199951,
                "association": {},
                "pose_keypoints": (
                    [[1.0, 1.0, 0.8], [2.0, 2.0, 0.3]]
                    + [[0.0, 0.0, 0.1]] * 15
                ),
            },
            {
                "slot_id": "B",
                "camera_role": "outside",
                "local_track_id": 9,
                "timestamp_ms": 800.0,
                "frame_index": 8,
                "bbox": [100, 500, 600, 1079],
                "frame_size": [1920, 1080],
                "detection_confidence": 0.7,
                "association": {},
                "pose_keypoints": [[1.0, 1.0, 0.9]] * 17,
            },
        )
    )

    summary = rendered.perception_endpoint_summary(
        tape,
        {"direction": "exit", "timestamp_ms": 300.0},
    )

    assert summary["source_role"] == "inside"
    assert summary["destination_role"] == "outside"
    assert summary["source_last"] == {
        "timestamp_ms": 200.0,
        "from_crossing_ms": -100.0,
        "frame_index": 2,
        "local_track_id": 7,
        "bbox_px": [0, 676, 39, 963],
        "bbox_width_fraction": 0.020313,
        "bbox_height_fraction": 0.265741,
        "bbox_center_x_fraction": 0.010156,
        "bbox_center_y_fraction": 0.758796,
        "detection_confidence": 0.199951,
        "pose_keypoints_at_025": 2,
        "clipped_edges": {
            "left": True,
            "top": False,
            "right": False,
            "bottom": False,
        },
    }
    assert summary["destination_first"]["timestamp_ms"] == 800.0
    assert summary["destination_first"]["clipped_edges"]["bottom"] is True


def test_perception_source_edge_timeline_keeps_candidates_and_tracker_lifecycle() -> None:
    tape = rendered.RuntimeTape(
        observations=(
            {
                "slot_id": "A",
                "camera_role": "inside",
                "local_track_id": 7,
                "timestamp_ms": 200.0,
                "frame_index": 2,
                "bbox": [0, 676, 39, 963],
                "frame_size": [1920, 1080],
                "detection_confidence": 0.199951,
                "association": {
                    "stage": "main",
                    "cost": 0.3,
                    "margin": 0.5,
                    "reciprocal": True,
                },
                "pose_keypoints": [[0.0, 0.0, 0.0]] * 17,
            },
        ),
        camera_samples=(
            rendered.CameraSample(
                slot_id="A",
                camera_role="inside",
                timestamp_ms=100.0,
                frame_index=1,
            ),
            rendered.CameraSample(
                slot_id="A",
                camera_role="inside",
                timestamp_ms=200.0,
                frame_index=2,
            ),
        ),
    )
    perception = {
        "roles": {
            "inside": {
                "raw_detector_timeline": [
                    {
                        "frame_index": 1,
                        "timestamp_ms": 100.0,
                        "candidates": [],
                    },
                    {
                        "frame_index": 2,
                        "timestamp_ms": 200.0,
                        "candidates": [
                            {
                                "bbox_px": [0, 678, 39, 964],
                                "confidence": 0.2,
                            }
                        ],
                    },
                ],
                "tracker_lifecycle_timeline": [
                    {
                        "frame_index": 1,
                        "timestamp_ms": 100.0,
                        "active_track_ids": [],
                        "lost_track_ids": [7],
                    },
                    {
                        "frame_index": 2,
                        "timestamp_ms": 200.0,
                        "active_track_ids": [7],
                        "lost_track_ids": [],
                    },
                ],
            }
        }
    }

    timeline = rendered.perception_source_edge_timeline(
        tape,
        perception,
        {"direction": "exit", "timestamp_ms": 300.0},
        lookback_ms=250.0,
        lookahead_ms=0.0,
    )

    assert timeline["source_role"] == "inside"
    assert [row["frame_index"] for row in timeline["frames"]] == [1, 2]
    assert timeline["frames"][0]["candidates"] == []
    assert timeline["frames"][0]["lost_track_ids"] == [7]
    assert timeline["frames"][1]["active_track_ids"] == [7]
    assert timeline["frames"][1]["candidates"][0]["confidence"] == 0.2
    assert timeline["frames"][1]["tracks"] == [
        {
            "local_track_id": 7,
            "bbox_px": [0, 676, 39, 963],
            "bbox_width_fraction": 0.020313,
            "bbox_height_fraction": 0.265741,
            "detection_confidence": 0.199951,
            "association": {
                "stage": "main",
                "cost": 0.3,
                "margin": 0.5,
                "reciprocal": True,
            },
        }
    ]


def test_raw_detector_snapshot_maps_to_original_pixels_and_keeps_candidates() -> None:
    result = SimpleNamespace(
        detection_rows=np.array(
            [
                [10.0, 20.0, 110.0, 220.0, 0.25, 0.0],
                [100.0, 50.0, 300.0, 350.0, 0.80, 0.0],
            ],
            dtype=np.float32,
        ),
        detection_frame_shape=None,
    )

    snapshot = rendered._raw_detector_snapshot(
        result,
        frame_index=7,
        timestamp_ms=466.6667,
        original_shape=(360, 640),
    )

    assert snapshot == {
        "frame_index": 7,
        "timestamp_ms": 466.667,
        "candidates": [
            {
                "bbox_px": [100, 50, 300, 350],
                "bbox_width_fraction": 0.3125,
                "bbox_height_fraction": 0.833333,
                "bbox_center_x_fraction": 0.3125,
                "bbox_center_y_fraction": 0.555556,
                "confidence": 0.8,
                "class_id": 0,
            },
            {
                "bbox_px": [10, 20, 110, 220],
                "bbox_width_fraction": 0.15625,
                "bbox_height_fraction": 0.555556,
                "bbox_center_x_fraction": 0.09375,
                "bbox_center_y_fraction": 0.333333,
                "confidence": 0.25,
                "class_id": 0,
            },
        ],
    }


def test_render_resolutions_keep_fidelity_default_and_fast_sweep_size() -> None:
    assert (rendered.DEFAULT_RENDER_WIDTH, rendered.DEFAULT_RENDER_HEIGHT) == (1920, 1080)
    assert (rendered.FAST_RENDER_WIDTH, rendered.FAST_RENDER_HEIGHT) == (640, 360)


def test_blender_discovery_prefers_explicit_binary(tmp_path: Path) -> None:
    fake = tmp_path / "blender.exe"
    fake.write_bytes(b"fake")
    assert rendered.discover_blender(fake) == fake.resolve()


def test_reused_render_requires_same_physical_spec() -> None:
    requested = {"direction": "entry", "fps": 15.0, "output_dir": "new"}
    rendered._validate_reused_spec(
        {"direction": "entry", "fps": 15.0, "output_dir": "old", "renderer": {"version": "bound"}},
        requested,
    )
    with pytest.raises(ValueError, match="cached render owns fps"):
        rendered._validate_reused_spec(
            {"direction": "entry", "fps": 30.0},
            requested,
        )


def test_production_tape_uses_production_pose_enricher_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    assert cv2.imwrite(str(tmp_path / "inside-0000.png"), frame)
    assert cv2.imwrite(str(tmp_path / "outside-0000.png"), frame)
    keypoints = tuple((float(index), float(index + 1), 0.9) for index in range(17))
    fake_results = [
        SimpleNamespace(
            tracker_active_ids=[7],
            tracker_lost_ids=[],
            detection_rows=np.ones((1, 6), dtype=np.float32),
            person_tracks=[
                PersonTrack(
                    track_id=7,
                    bbox=(100, 50, 300, 350),
                    confidence=0.8,
                    pose_keypoints=keypoints,
                )
            ],
        ),
        SimpleNamespace(
            tracker_active_ids=[],
            tracker_lost_ids=[],
            detection_rows=np.empty((0, 6), dtype=np.float32),
            person_tracks=[],
        ),
    ]

    class FakeProductionTracker:
        last_topdown_pose_fresh_instances = 0
        last_topdown_pose_cached_instances = 1

        def track_frames(self, frames, *, stream_indices, detector_frames):
            assert len(frames) == len(detector_frames) == 2
            assert stream_indices == [0, 1]
            return fake_results

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        rendered,
        "create_person_tracker",
        lambda _config, *, frame_rates: FakeProductionTracker(),
    )
    production = SimpleNamespace(
        app=SimpleNamespace(
            model=SimpleNamespace(topdown_pose_input=(640, 384)),
        )
    )
    manifest = {
        "fps": 15.0,
        "source_frames": 1,
        "images": [
            {"role": "inside", "source_frame": 0, "path": "inside-0000.png"},
            {"role": "outside", "source_frame": 0, "path": "outside-0000.png"},
        ],
    }

    tape, stats = rendered._production_tape(
        output_dir=tmp_path,
        manifest=manifest,
        production=production,
    )

    assert len(tape.observations) == 1
    assert tape.observations[0]["pose_keypoints"] == [list(point) for point in keypoints]
    assert stats["roles"]["inside"]["pose_matched_frames"] == [0]
    assert stats["roles"]["inside"]["raw_detector_first"] is not None
    assert stats["roles"]["inside"]["raw_detector_last"] is not None
    assert stats["roles"]["inside"]["raw_detector_timeline"] == [
        {
            "frame_index": 0,
            "timestamp_ms": 0.0,
            "candidates": [
                {
                    "bbox_px": [1, 1, 1, 1],
                    "bbox_width_fraction": 0.0,
                    "bbox_height_fraction": 0.0,
                    "bbox_center_x_fraction": 0.001563,
                    "bbox_center_y_fraction": 0.002778,
                    "confidence": 1.0,
                    "class_id": 1,
                }
            ],
        }
    ]
    assert stats["roles"]["outside"]["raw_detector_timeline"] == [
        {"frame_index": 0, "timestamp_ms": 0.0, "candidates": []}
    ]
    assert stats["roles"]["inside"]["tracker_lifecycle_timeline"] == [
        {
            "frame_index": 0,
            "timestamp_ms": 0.0,
            "active_track_ids": [7],
            "lost_track_ids": [],
        }
    ]
    assert stats["pose"] == {"fresh_instances": 0, "cached_instances": 1}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (("fps", 2.0, "fps"), ("duration_seconds", 60.0, "duration"), ("width", 200, "render size")),
)
def test_render_spec_rejects_unbounded_pilot_values(
    tmp_path: Path,
    field: str,
    value: float,
    message: str,
) -> None:
    kwargs = dict(
        output_dir=tmp_path,
        direction="entry",
        fps=15.0,
        duration_seconds=3.2,
        width=640,
        height=360,
        route_x_m=2.9,
        clip="Walk_Loop",
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=message):
        rendered.build_render_spec(**kwargs)
