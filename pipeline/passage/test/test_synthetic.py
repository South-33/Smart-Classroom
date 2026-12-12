from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.timing import apply_temporal_phase
from pipeline.passage.training.train import samples_for_world
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    Scene,
    _tracker_args,
    actor_state,
    generate_continuous_stream_worlds,
    generate_crowded_detection_stream,
    generate_dense_crowd_worlds,
    generate_handoff_robustness_worlds,
    generate_local_multiplicity_worlds,
    generate_tangential_edge_transfer_worlds,
    installed_research_cameras,
    synthetic_observation_stress,
    truth_for_crowded_world,
    _TANGENTIAL_BODY_CLEARANCE_M,
)


def test_tangential_edge_transfer_worlds_keep_matched_physical_prefix() -> None:
    worlds = generate_tangential_edge_transfer_worlds(
        8,
        split="unit-tangential-edge",
        base_seed=24680,
    )

    assert [world.pattern for world in worlds] == [
        "tangential_edge_exit",
        "tangential_edge_turnback",
    ] * 4
    assert len({world.seed for world in worlds}) == len(worlds)
    assert worlds == generate_tangential_edge_transfer_worlds(
        8,
        split="unit-tangential-edge",
        base_seed=24680,
    )
    for positive, control in zip(worlds[::2], worlds[1::2], strict=True):
        exit_actor = positive.actors[0]
        control_actor = control.actors[0]
        assert exit_actor.height == control_actor.height
        assert exit_actor.start_ms == control_actor.start_ms
        assert exit_actor.end_ms == control_actor.end_ms
        exit_points = [(row[1], row[2]) for row in exit_actor.floor_trajectory]
        control_points = [(row[1], row[2]) for row in control_actor.floor_trajectory]
        common_prefix = []
        for exit_point, control_point in zip(exit_points, control_points, strict=False):
            if exit_point != control_point:
                break
            common_prefix.append(exit_point)
        assert len(common_prefix) >= 4
        assert all(y >= _TANGENTIAL_BODY_CLEARANCE_M for _, y in common_prefix)
        for actor in (exit_actor, control_actor):
            points = [(row[1], row[2]) for row in actor.floor_trajectory]
            assert all(
                _wall_clear(before, after, _TANGENTIAL_BODY_CLEARANCE_M, positive.scene)
                for before, after in zip(points, points[1:])
            )
        assert [truth.direction for truth in truth_for_crowded_world(positive)] == ["exit"]
        assert truth_for_crowded_world(control) == []
        assert min(row[2] for row in control_actor.floor_trajectory) > 0.0
        assert control_actor.floor_trajectory[-1][1] < positive.scene.doorway_min_x


def test_tangential_edge_transfer_can_use_authored_camera_scene() -> None:
    scene, cameras = reference_classroom()
    authored = generate_tangential_edge_transfer_worlds(
        2,
        split="unit-tangential-authored-scene",
        base_seed=24681,
        scene=scene,
    )
    legacy = generate_tangential_edge_transfer_worlds(
        2,
        split="unit-tangential-authored-scene",
        base_seed=24681,
    )

    assert all(world.scene == scene for world in authored)
    assert cameras["inside"].origin == (3.1537, 0.2211, 1.616)
    assert authored[0].actors[0].floor_trajectory != legacy[0].actors[0].floor_trajectory
    positive, control = authored
    exit_points = [(row[1], row[2]) for row in positive.actors[0].floor_trajectory]
    control_points = [(row[1], row[2]) for row in control.actors[0].floor_trajectory]
    assert all(
        _wall_clear(before, after, _TANGENTIAL_BODY_CLEARANCE_M, scene)
        for actor in (positive.actors[0], control.actors[0])
        for before, after in zip(
            [(row[1], row[2]) for row in actor.floor_trajectory],
            [(row[1], row[2]) for row in actor.floor_trajectory][1:],
        )
    )
    assert [truth.direction for truth in truth_for_crowded_world(positive)] == ["exit"]
    assert truth_for_crowded_world(control) == []
    assert exit_points[:4] == control_points[:4]


def test_tangential_edge_transfer_is_optional_curriculum_family() -> None:
    from dataclasses import fields

    counts = CurriculumCounts(
        **{
            field.name: 6 if field.name == "tangential_edge_transfer" else 0
            for field in fields(CurriculumCounts)
        }
    )
    items = build_curriculum(
        split="unit-tangential-curriculum",
        counts=counts,
        base_seed=13579,
    )

    assert len(items) == 6
    assert {item.family for item in items} == {"tangential_edge_transfer"}
    assert [item.world.pattern for item in items] == [
        "tangential_edge_exit",
        "tangential_edge_turnback",
    ] * 3


def test_dense_crowd_worlds_reach_model_capacity_and_include_controls() -> None:
    worlds = generate_dense_crowd_worlds(24, split="unit-dense", base_seed=2468)

    assert all(6 <= len(world.actors) <= 16 for world in worlds)
    assert any(len(world.actors) > 8 for world in worlds)
    assert all(actor.scenario == "goal_walk" for world in worlds for actor in world.actors)
    assert {world.pattern for world in worlds} >= {"dense_entry", "dense_exit", "dense_double_entry",
        "dense_double_exit", "dense_counterflow", "dense_no_crossing", "dense_shuttle", "dense_turnback",
        "dense_sequential_exit", "dense_sequential_turnback", "dense_sequential_no_crossing"}
    pattern_counts = Counter(world.pattern for world in worlds)
    assert sum(pattern_counts[pattern] for pattern in {
        "dense_no_crossing", "dense_turnback",
        "dense_sequential_turnback", "dense_sequential_no_crossing",
    }) == 12
    truth_by_pattern = {
        pattern: [
            [truth.direction for truth in truth_for_crowded_world(world)]
            for world in worlds
            if world.pattern == pattern
        ]
        for pattern in Counter(world.pattern for world in worlds)
    }
    allowed = {"dense_entry": {"entry"}, "dense_exit": {"exit"},
               "dense_double_entry": {"entry"}, "dense_double_exit": {"exit"},
               "dense_counterflow": {"entry", "exit"}, "dense_no_crossing": set(),
               "dense_shuttle": {"entry", "exit"}, "dense_turnback": set(),
               "dense_sequential_exit": {"exit"},
               "dense_sequential_turnback": set(),
               "dense_sequential_no_crossing": set()}
    for pattern, rows in truth_by_pattern.items():
        assert all(set(row) <= allowed[pattern] for row in rows)
    assert sum(map(len, truth_by_pattern["dense_entry"])) > 0
    assert sum(map(len, truth_by_pattern["dense_exit"])) > 0
    sequential_exit_times = [
        sorted(
            truth.timestamp_ms
            for truth in truth_for_crowded_world(world)
            if truth.direction == "exit"
        )
        for world in worlds
        if world.pattern == "dense_sequential_exit"
    ]
    assert len(sequential_exit_times) == 4
    assert all(len(times) >= 3 for times in sequential_exit_times)
    assert all(times[-1] - times[0] >= 2_500.0 for times in sequential_exit_times)
    assert all(
        not truth_for_crowded_world(world)
        for world in worlds
        if world.pattern in {
            "dense_sequential_turnback",
            "dense_sequential_no_crossing",
        }
    )


def test_dense_crowd_worlds_reach_high_observed_tracker_occupancy() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        reverse_edge_negative=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=0,
        dense_crowd=12,
    )
    items = build_curriculum(split="unit-dense-observed", counts=counts, base_seed=3579)


    peak_inside = 0
    peak_outside = 0
    for item in items:
        build = samples_for_world(item, include_pose=False)
        assert build.tape is not None
        by_role: dict[str, dict[float, set[int]]] = {"inside": {}, "outside": {}}
        for row in build.tape.observations:
            role = row["camera_role"]
            if role in by_role:
                by_role[role].setdefault(float(row["timestamp_ms"]), set()).add(
                    int(row["local_track_id"])
                )
        peak_inside = max(peak_inside, max((len(ids) for ids in by_role["inside"].values()), default=0))
        peak_outside = max(peak_outside, max((len(ids) for ids in by_role["outside"].values()), default=0))
        if peak_inside > 8 and peak_outside >= 3:
            break

    assert peak_inside > 8
    assert peak_outside >= 3


def test_dense_crowd_curriculum_applies_merge_split_stress_to_controls_too() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        reverse_edge_negative=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=0,
        dense_crowd=8,
    )
    items = build_curriculum(
        split="unit-dense-merge-split",
        counts=counts,
        base_seed=3581,
    )

    assert {item.world.pattern for item in items} == {
        "dense_entry",
        "dense_exit",
        "dense_double_entry",
        "dense_double_exit",
        "dense_counterflow",
        "dense_no_crossing",
        "dense_shuttle",
        "dense_turnback",
    }
    for item in items:
        assert item.observation_options is not None
        artifacts = item.observation_options["detector_artifacts"]
        assert artifacts["name"] == "synthetic_dense_merge_split_v1"
        assert artifacts["merge_burst_max_frames"] >= artifacts["merge_burst_min_frames"] >= 6


def test_synthetic_scorer_labels_are_opt_in_and_runtime_aligned() -> None:
    counts = CurriculumCounts(
        ordinary=1,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
    )
    item = build_curriculum(
        split="unit-retained-scorer-labels",
        counts=counts,
        base_seed=3580,
    )[0]

    default = samples_for_world(item, include_pose=False)
    assert default.scorer_labels == ()

    retained = samples_for_world(
        item,
        include_pose=False,
        retain_scorer_labels=True,
    )
    assert retained.tape is not None
    assert len(retained.scorer_labels) == len(retained.tape.observations)
    assert retained.scorer_labels
    for observation, label in zip(
        retained.tape.observations,
        retained.scorer_labels,
        strict=True,
    ):
        assert (
            observation["slot_id"],
            observation["camera_role"],
            observation["local_track_id"],
            observation["frame_index"],
        ) == (
            label["slot_id"],
            label["camera_role"],
            label["local_track_id"],
            label["frame_index"],
        )
        assert "actor_id" not in observation
        assert "actor_ids" not in observation


def test_continuous_stream_worlds_keep_background_active_across_repeated_events() -> None:
    worlds = generate_continuous_stream_worlds(4, split="unit-continuous", base_seed=1234)

    truth_counts = [len(truth_for_crowded_world(world)) for world in worlds]
    assert truth_counts == [3, 3, 2, 0]
    for world in worlds:
        background = world.actors[0]
        assert background.scenario in {"inside_edge_linger", "outside_edge_linger"}
        assert background.start_ms <= 150.0
        assert background.end_ms >= 18_000.0
        midpoint = (background.start_ms + background.end_ms) * 0.5
        assert actor_state(background, midpoint) is not None


def test_handoff_robustness_balances_fragmentation_and_exit_handoffs() -> None:
    worlds = generate_handoff_robustness_worlds(
        16,
        split="unit-handoff",
        base_seed=4321,
    )

    negatives = [
        world
        for world in worlds
        if world.pattern
        in {
            "inside_fragmentation_negative",
            "inside_reacquisition_negative",
            "inside_extreme_edge_churn_negative",
            "inside_fragmented_retreat_negative",
        }
    ]
    positives = [
        world
        for world in worlds
        if world.pattern
        in {
            "sparse_exit_handoff",
            "sparse_exit_reacquisition",
            "sparse_exit_extreme_edge_churn",
            "fragmented_exit_handoff",
        }
    ]
    assert len(negatives) == len(positives) == 8
    assert Counter(world.pattern for world in worlds) == {
        "inside_fragmentation_negative": 2,
        "sparse_exit_handoff": 2,
        "inside_reacquisition_negative": 2,
        "sparse_exit_reacquisition": 2,
        "inside_extreme_edge_churn_negative": 2,
        "sparse_exit_extreme_edge_churn": 2,
        "inside_fragmented_retreat_negative": 2,
        "fragmented_exit_handoff": 2,
    }
    assert all(not truth_for_crowded_world(world) for world in negatives)
    assert all(
        [truth.direction for truth in truth_for_crowded_world(world)] == ["exit"]
        for world in positives
    )
    assert all(len(world.actors) == 1 for world in negatives)
    churn_negatives = [
        world
        for world in negatives
        if world.pattern != "inside_fragmented_retreat_negative"
    ]
    assert all(
        world.actors[0].scenario in {"inside_edge_wander", "inside_extreme_edge_wander"}
        for world in churn_negatives
    )
    subject_negative = next(
        world
        for world in negatives
        if world.pattern == "inside_fragmented_retreat_negative"
    )
    assert subject_negative.actors[0].scenario == "inside_retreat"
    churn_positives = [
        world for world in positives if world.pattern != "fragmented_exit_handoff"
    ]
    assert all(len(world.actors) == 2 for world in churn_positives)
    assert all(
        sum(
            actor.scenario in {"inside_edge_wander", "inside_extreme_edge_wander"}
            for actor in world.actors
        ) == 1
        for world in churn_positives
    )
    assert all(
        sum(actor.scenario in {"exit", "near_jamb_exit"} for actor in world.actors)
        == 1
        for world in churn_positives
    )
    subject_positive = next(
        world for world in positives if world.pattern == "fragmented_exit_handoff"
    )
    assert len(subject_positive.actors) == 1
    assert subject_positive.actors[0].scenario == "fragmented_jamb_exit"
    assert 2.15 <= float(subject_positive.actors[0].x) <= 2.55
    assert all(
        float(world.actors[0].end_ms) - float(world.actors[0].start_ms) >= 15_000.0
        for world in negatives
        if world.pattern != "inside_fragmented_retreat_negative"
    )


def test_fragmented_exit_handoff_splits_true_crossing_actor_before_transfer() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=8,
    )
    items = build_curriculum(
        split="unit-subject-fragmentation",
        counts=counts,
        base_seed=20272411,
    )
    positive = next(
        item for item in items if item.world.pattern == "fragmented_exit_handoff"
    )
    negative = next(
        item
        for item in items
        if item.world.pattern == "inside_fragmented_retreat_negative"
    )

    positive_actor = positive.world.actors[0]
    positive_blackouts = tuple(
        dict((positive.observation_options or {}).get("visibility") or {}).get(
            "forced_actor_blackout_progress"
        )
        or ()
    )
    positive_detector = dict(
        (positive.observation_options or {}).get("detector") or {}
    )
    assert positive_detector["base_dropout_probability"] == 0.0
    assert positive_detector["visibility_dropout_weight"] == 0.0
    assert positive_detector["low_confidence_probability"] == 0.0
    assert len(positive_blackouts) == 1
    assert positive_blackouts[0][0] == "inside"
    assert positive_blackouts[0][1] == positive_actor.actor_id
    positive_blackout_ms = (
        float(positive_blackouts[0][3]) - float(positive_blackouts[0][2])
    ) * (float(positive_actor.end_ms) - float(positive_actor.start_ms))
    assert 1_700.0 <= positive_blackout_ms <= 1_900.0
    positive_truth = truth_for_crowded_world(positive.world)
    assert [truth.direction for truth in positive_truth] == ["exit"]
    positive_blackout_end_ms = float(positive_actor.start_ms) + float(
        positive_blackouts[0][3]
    ) * (float(positive_actor.end_ms) - float(positive_actor.start_ms))
    assert 1_450.0 <= float(positive_truth[0].timestamp_ms) - positive_blackout_end_ms <= 1_550.0

    positive_build = samples_for_world(positive, include_pose=False)
    assert ("inside", positive_actor.actor_id) in positive_build.fragmented_actor_camera_roles
    assert positive_build.tape is not None
    runtime_positive = apply_temporal_phase(positive)
    runtime_positive_truth = truth_for_crowded_world(runtime_positive.world)
    assert [truth.direction for truth in runtime_positive_truth] == ["exit"]
    truth_ms = float(runtime_positive_truth[0].timestamp_ms)
    inside_rows = sorted(
        (
            row
            for row in positive_build.tape.observations
            if row["camera_role"] == "inside"
        ),
        key=lambda row: float(row["timestamp_ms"]),
    )
    outside_rows = sorted(
        (
            row
            for row in positive_build.tape.observations
            if row["camera_role"] == "outside"
        ),
        key=lambda row: float(row["timestamp_ms"]),
    )
    inside_before_truth = [
        row for row in inside_rows if float(row["timestamp_ms"]) <= truth_ms
    ]
    assert inside_before_truth
    final_source_id = int(inside_before_truth[-1]["local_track_id"])
    final_source_rows = [
        row
        for row in inside_rows
        if int(row["local_track_id"]) == final_source_id
    ]
    earlier_source_rows = [
        row
        for row in inside_rows
        if int(row["local_track_id"]) != final_source_id
        and float(row["timestamp_ms"]) < min(
            float(value["timestamp_ms"]) for value in final_source_rows
        )
    ]
    assert earlier_source_rows
    tracker_id_gap_ms = min(
        float(row["timestamp_ms"]) for row in final_source_rows
    ) - max(float(row["timestamp_ms"]) for row in earlier_source_rows)
    assert 1_500.0 <= tracker_id_gap_ms <= 2_200.0
    assert truth_ms - float(inside_before_truth[-1]["timestamp_ms"]) <= 700.0
    first_destination_ms = min(
        float(row["timestamp_ms"])
        for row in outside_rows
        if float(row["timestamp_ms"]) >= truth_ms - 300.0
    )
    assert first_destination_ms - truth_ms <= 1_500.0

    negative_actor = negative.world.actors[0]
    negative_blackouts = tuple(
        dict((negative.observation_options or {}).get("visibility") or {}).get(
            "forced_actor_blackout_progress"
        )
        or ()
    )
    assert dict((negative.observation_options or {}).get("detector") or {}) == (
        positive_detector
    )
    assert ("outside", negative_actor.actor_id, 0.0, 1.0) in negative_blackouts
    inside_negative = [row for row in negative_blackouts if row[0] == "inside"]
    assert len(inside_negative) == 1
    negative_blackout_ms = (
        float(inside_negative[0][3]) - float(inside_negative[0][2])
    ) * (float(negative_actor.end_ms) - float(negative_actor.start_ms))
    assert 1_700.0 <= negative_blackout_ms <= 1_900.0
    negative_anchor_ms = float(negative_actor.start_ms) + 0.5 * (
        float(negative_actor.end_ms) - float(negative_actor.start_ms)
    )
    negative_blackout_end_ms = float(negative_actor.start_ms) + float(
        inside_negative[0][3]
    ) * (float(negative_actor.end_ms) - float(negative_actor.start_ms))
    assert 1_450.0 <= negative_anchor_ms - negative_blackout_end_ms <= 1_550.0
    assert not truth_for_crowded_world(negative.world)

    negative_build = samples_for_world(negative, include_pose=False)
    assert ("inside", negative_actor.actor_id) in negative_build.fragmented_actor_camera_roles


def test_authored_blackouts_survive_an_independent_low_confidence_seed() -> None:
    from dataclasses import fields

    counts = CurriculumCounts(**{
        field.name: 4 if field.name == "handoff_robustness" else 0
        for field in fields(CurriculumCounts)
    })
    items = build_curriculum(split="p066-train", counts=counts, base_seed=202610221)
    negative = items[0]
    assert negative.world.seed == 1884355349890580863
    build = samples_for_world(negative, include_pose=False)
    assert build.fragmented_actor_role_pairs >= 1
    assert build.max_track_ids_per_actor_role >= 2
    assert not truth_for_crowded_world(negative.world)
    assert items[0].observation_options["detector"] == items[1].observation_options["detector"]

    reacquisition = samples_for_world(items[2], include_pose=False)
    assert reacquisition.reacquired_actor_role_pairs >= 1
    assert reacquisition.max_same_track_gap_ms >= 500
    assert reacquisition.fragmented_actor_role_pairs >= 1
    assert items[2].observation_options["detector"] == items[3].observation_options["detector"]


def test_handoff_fragmentation_curriculum_forces_real_tracker_id_breaks() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=2,
    )
    items = build_curriculum(
        split="unit-real-fragmentation",
        counts=counts,
        base_seed=8765,
    )
    negative = next(
        item
        for item in items
        if item.world.pattern == "inside_fragmentation_negative"
    )
    actor = negative.world.actors[0]
    options = dict(negative.observation_options or {})
    visibility = dict(options.get("visibility") or {})
    blackouts = tuple(visibility.get("forced_actor_blackout_progress") or ())

    assert len(blackouts) == 5
    inside_blackouts = [row for row in blackouts if row[0] == "inside"]
    outside_blackouts = [row for row in blackouts if row[0] == "outside"]
    assert len(inside_blackouts) == 4
    assert outside_blackouts == [("outside", actor.actor_id, 0.0, 1.0)]
    assert all(row[1] == actor.actor_id for row in inside_blackouts)
    assert all(float(row[3]) - float(row[2]) >= 0.104 for row in inside_blackouts)

    build = samples_for_world(negative, include_pose=False)
    assert build.fragmented_actor_role_pairs >= 1
    assert build.max_track_ids_per_actor_role >= 4
    assert not truth_for_crowded_world(negative.world)


def test_sparse_exit_handoff_uses_same_churn_observation_stress_as_negative() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=2,
    )
    items = build_curriculum(
        split="unit-matched-handoff",
        counts=counts,
        base_seed=8766,
    )
    positive = next(
        item for item in items if item.world.pattern == "sparse_exit_handoff"
    )
    churn_actor = next(
        actor for actor in positive.world.actors if actor.scenario == "inside_edge_wander"
    )
    blackouts = tuple(
        dict((positive.observation_options or {}).get("visibility") or {}).get(
            "forced_actor_blackout_progress"
        )
        or ()
    )
    assert len(blackouts) == 5
    assert all(
        row[1] == churn_actor.actor_id
        for row in blackouts
    )
    assert [truth.direction for truth in truth_for_crowded_world(positive.world)] == [
        "exit"
    ]


def test_handoff_reacquisition_curriculum_forces_same_track_reappearance() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=4,
    )
    items = build_curriculum(
        split="handoff-transition-decoy-fifo-v1-train-broad",
        counts=counts,
        base_seed=2026127601,
    )
    negative = next(
        item
        for item in items
        if item.world.pattern == "inside_reacquisition_negative"
    )
    actor = negative.world.actors[0]
    assert negative.world.seed == 4316856420717659555
    visibility = dict((negative.observation_options or {}).get("visibility") or {})
    camera = dict((negative.observation_options or {}).get("camera") or {})
    blackouts = tuple(visibility.get("forced_actor_blackout_progress") or ())
    inside_blackouts = [row for row in blackouts if row[0] == "inside"]

    assert len(inside_blackouts) == 4
    widths = [float(row[3]) - float(row[2]) for row in inside_blackouts]
    assert sum(width < 0.08 for width in widths) == 3
    assert sum(width >= 0.104 for width in widths) == 1
    assert all(row[1] == actor.actor_id for row in inside_blackouts)
    assert camera == {"randomize_geometry": 0.0}

    build = samples_for_world(negative, include_pose=False)
    assert build.reacquired_actor_role_pairs >= 1
    assert build.max_same_track_gap_ms >= 500.0
    assert build.fragmented_actor_role_pairs >= 1
    assert build.max_track_ids_per_actor_role >= 2
    assert not truth_for_crowded_world(negative.world)


def test_extreme_edge_churn_uses_wide_same_side_geometry() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=6,
    )
    items = build_curriculum(
        split="unit-extreme-edge-churn",
        counts=counts,
        base_seed=20272044,
    )
    negative = next(
        item
        for item in items
        if item.world.pattern == "inside_extreme_edge_churn_negative"
    )
    assert negative.world.actors[0].scenario == "inside_extreme_edge_wander"
    assert "detector_artifacts" not in (negative.observation_options or {})
    assert not truth_for_crowded_world(negative.world)

    build = samples_for_world(negative, include_pose=False)
    assert build.fragmented_actor_role_pairs >= 1
    rows = [
        row
        for row in build.tape.observations
        if row["camera_role"] == "inside" and row.get("bbox")
    ]
    centers = []
    heights = []
    for row in rows:
        frame_width, frame_height = row["frame_size"]
        x1, y1, x2, y2 = row["bbox"]
        centers.append((float(x1) + float(x2)) * 0.5 / float(frame_width))
        heights.append((float(y2) - float(y1)) / float(frame_height))
    assert min(centers) <= 0.12
    assert min(heights) <= 0.30
    assert max(heights) >= 0.30


def test_sparse_exit_extreme_edge_churn_keeps_real_exit_in_same_stress() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=6,
    )
    items = build_curriculum(
        split="unit-extreme-edge-churn-positive",
        counts=counts,
        base_seed=20272045,
    )
    positive = next(
        item for item in items if item.world.pattern == "sparse_exit_extreme_edge_churn"
    )
    churn_actor = next(
        actor
        for actor in positive.world.actors
        if actor.scenario == "inside_extreme_edge_wander"
    )
    assert churn_actor is not None
    assert "detector_artifacts" not in (positive.observation_options or {})
    assert [truth.direction for truth in truth_for_crowded_world(positive.world)] == [
        "exit"
    ]


def test_sparse_exit_reacquisition_matches_negative_churn_stress() -> None:
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=4,
    )
    items = build_curriculum(
        split="unit-matched-reacquisition",
        counts=counts,
        base_seed=9877,
    )
    negative = next(
        item
        for item in items
        if item.world.pattern == "inside_reacquisition_negative"
    )
    positive = next(
        item
        for item in items
        if item.world.pattern == "sparse_exit_reacquisition"
    )
    negative_windows = tuple(
        dict((negative.observation_options or {}).get("visibility") or {}).get(
            "forced_actor_blackout_progress"
        )
        or ()
    )
    positive_windows = tuple(
        dict((positive.observation_options or {}).get("visibility") or {}).get(
            "forced_actor_blackout_progress"
        )
        or ()
    )

    assert len(negative_windows) == len(positive_windows) == 5
    assert [round(row[3] - row[2], 3) for row in negative_windows[1:]] == pytest.approx(
        [round(row[3] - row[2], 3) for row in positive_windows[1:]],
        abs=0.02,
    )
    assert [truth.direction for truth in truth_for_crowded_world(positive.world)] == [
        "exit"
    ]


def test_visibility_profile_actor_blackout_uses_progress_not_absolute_time() -> None:
    profile = SyntheticVisibilityProfile(
        forced_actor_blackout_progress=(("inside", "actor-1", 0.25, 0.40),)
    )

    assert profile.allows(
        "inside",
        0.9,
        actor_id="actor-1",
        actor_progress=0.20,
    )
    assert not profile.allows(
        "inside",
        0.9,
        actor_id="actor-1",
        actor_progress=0.30,
    )
    assert profile.allows(
        "inside",
        0.9,
        actor_id="actor-2",
        actor_progress=0.30,
    )


def test_visibility_profile_forced_actor_box_crop_is_bounded_and_scoped() -> None:
    profile = SyntheticVisibilityProfile(
        forced_actor_box_crop_progress=(
            ("inside", "actor-1", 0.25, 0.40, 0.10, 0.20, 0.30, 0.10),
        )
    )

    assert profile.crop_bbox(
        "inside",
        (0.0, 0.0, 100.0, 200.0),
        actor_id="actor-1",
        actor_progress=0.30,
    ) == pytest.approx((10.0, 40.0, 70.0, 180.0))
    assert profile.crop_bbox(
        "outside",
        (0.0, 0.0, 100.0, 200.0),
        actor_id="actor-1",
        actor_progress=0.30,
    ) == (0.0, 0.0, 100.0, 200.0)
    assert profile.crop_bbox(
        "inside",
        (0.0, 0.0, 100.0, 200.0),
        actor_id="actor-1",
        actor_progress=0.50,
    ) == (0.0, 0.0, 100.0, 200.0)

    with pytest.raises(ValueError, match="retain positive"):
        SyntheticVisibilityProfile(
            forced_actor_box_crop_progress=(
                ("inside", "actor-1", 0.25, 0.40, 0.50, 0.0, 0.50, 0.0),
            )
        )


def test_detector_stress_is_seed_varied_and_synthetic_only() -> None:
    first = synthetic_observation_stress(1001)
    repeated = synthetic_observation_stress(1001)
    second = synthetic_observation_stress(1002)

    assert first == repeated
    assert first != second
    assert first.name == "synthetic_seed_varied_detector_stress_v1"


def test_local_multiplicity_worlds_balance_doubles_and_two_person_confusers() -> None:
    worlds = generate_local_multiplicity_worlds(
        12,
        split="unit-local-multiplicity",
        base_seed=5678,
    )

    patterns = [world.pattern for world in worlds]
    assert patterns[:6] == [
        "local_double_entry",
        "local_double_exit",
        "local_entry_single_confuser",
        "local_exit_single_confuser",
        "local_opposite_crossings",
        "local_dual_passby",
    ]
    truth_counts = [len(truth_for_crowded_world(world)) for world in worlds[:6]]
    assert truth_counts == [2, 2, 1, 1, 2, 0]
    for world in worlds:
        assert len(world.actors) == 2
        separation = abs(float(world.actors[0].x) - float(world.actors[1].x))
        assert 0.45 <= separation <= 0.70
from pipeline.passage.training.motion import MOTION_STRESS_STYLES, articulated_actor_frame
from pipeline.passage.training.timing import camera_pair_source_skew_ms
from pipeline.passage.training.synthetic import (
    COCO_KEYPOINT_NAMES,
    CAMERA_PITCH_ENVELOPE_DEG,
    SyntheticCadenceProfile,
    SyntheticDetectorArtifactProfile,
    SyntheticPoseProfile,
    SyntheticPoseObserver,
    SyntheticVisibilityProfile,
    _DetectorArtifactState,
    _detector_artifacts,
    assert_runtime_boundary,
    generate_passage_detection_stream,
    passage_detection_frame_count,
    runtime_track_replay,
    camera_pitch_variants,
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


def _runtime_observations(*args, **kwargs):
    tape, labels = runtime_track_replay(*args, **kwargs)
    return list(tape.observations), labels


@pytest.mark.parametrize(
    "world_seed",
    [
        2915571563899564583,
        1684175716539464637,
        16039944075697808230,
    ],
)
def test_installed_camera_timing_keeps_each_camera_clock_monotonic(
    world_seed: int,
) -> None:
    fps = 30.0
    frame_period_ms = 1000.0 / fps
    skew = camera_pair_source_skew_ms(
        world_seed=world_seed,
        frame_count=240,
        fps=fps,
    )

    for sign in (0.5, -0.5):
        timestamps = [
            frame_index * frame_period_ms + sign * value
            for frame_index, value in enumerate(skew)
        ]
        assert all(
            current >= previous - 1e-6
            for previous, current in zip(timestamps, timestamps[1:])
        )


def test_inside_edge_exit_is_active_symmetric_crossing_primitive() -> None:
    actor = Actor(
        actor_id="edge-exit",
        scenario="inside_edge_exit_left",  # type: ignore[arg-type]
        x=2.35,
        height=1.74,
        start_ms=200.0,
        end_ms=4_200.0,
    )
    duration = actor.end_ms - actor.start_ms
    start = actor_state(actor, actor.start_ms)
    near = actor_state(actor, actor.start_ms + duration * 0.34)
    peak = actor_state(actor, actor.start_ms + duration * 0.47)
    return_edge = actor_state(actor, actor.start_ms + duration * 0.61)
    crossing = actor_state(actor, actor.start_ms + duration * 0.78)
    end = actor_state(actor, actor.end_ms)
    assert all(row is not None for row in (start, near, peak, return_edge, crossing, end))
    assert near[0][0] == pytest.approx(actor.x + actor.near_offset_x_m)
    assert near[0][1] == pytest.approx(actor.near_y_m)
    assert peak[0][0] == pytest.approx(actor.x + actor.near_offset_x_m + actor.sweep_width_m)
    assert peak[0][1] == pytest.approx(actor.near_y_m + actor.sweep_depth_m)
    assert return_edge[0][0] == pytest.approx(actor.x + actor.near_offset_x_m + 0.04)
    assert return_edge[0][1] > 0.0
    assert crossing[0][0] == pytest.approx(actor.x)
    assert crossing[0][1] == pytest.approx(0.0)
    assert end[0][1] == pytest.approx(-1.10)
    assert actor_state(actor, actor.end_ms + 1.0) is None

    world = CrowdedWorld(
        world_id="edge-exit-world",
        split="unit",
        seed=919,
        pattern="reconstruction",  # type: ignore[arg-type]
        actors=(actor,),
    )
    truth = truth_for_crowded_world(world)
    assert len(truth) == 1
    assert truth[0].actor_id == actor.actor_id
    assert truth[0].direction == "exit"
    expected_frames = math.ceil(actor.end_ms / (1000.0 / 30.0)) + 1
    assert passage_detection_frame_count(world, fps=30.0) == expected_frames


def test_inside_edge_exit_can_keep_its_near_lane_through_the_doorway() -> None:
    actor = Actor(
        actor_id="edge-exit-offset-crossing",
        scenario="inside_edge_exit_left",  # type: ignore[arg-type]
        x=2.30,
        height=1.74,
        start_ms=200.0,
        end_ms=4_200.0,
        exit_crossing_offset_x_m=0.55,
    )
    duration = actor.end_ms - actor.start_ms

    crossing = actor_state(actor, actor.start_ms + duration * 0.78)
    end = actor_state(actor, actor.end_ms)

    assert crossing is not None and end is not None
    assert crossing[0][0] == pytest.approx(2.85)
    assert crossing[0][1] == pytest.approx(0.0)
    assert end[0][0] == pytest.approx(2.80)


def test_inside_edge_entry_passes_close_before_fanning_deeper() -> None:
    actor = Actor(
        actor_id="edge-entry",
        scenario="inside_edge_entry_left",
        x=2.85,
        height=1.80,
        start_ms=200.0,
        end_ms=4_200.0,
        near_y_m=0.36,
        sweep_width_m=0.30,
        retreat_x_m=1.60,
        retreat_y_m=1.20,
    )
    duration = actor.end_ms - actor.start_ms
    crossing = actor_state(actor, actor.start_ms + duration * 0.42)
    near = actor_state(actor, actor.start_ms + duration * 0.56)
    fan = actor_state(actor, actor.start_ms + duration * 0.70)
    end = actor_state(actor, actor.end_ms)

    assert crossing is not None and near is not None and fan is not None and end is not None
    assert crossing[0][0] == pytest.approx(actor.x)
    assert crossing[0][1] == pytest.approx(0.0)
    assert near[0][0] == pytest.approx(actor.x - 0.05)
    assert near[0][1] == pytest.approx(actor.near_y_m)
    assert fan[0][0] == pytest.approx(actor.x - actor.sweep_width_m)
    assert fan[0][1] > near[0][1]
    assert end[0][0] == pytest.approx(actor.x - actor.retreat_x_m)
    assert end[0][1] == pytest.approx(actor.retreat_y_m)

    world = CrowdedWorld(
        world_id="edge-entry-world",
        split="unit",
        seed=921,
        pattern="reconstruction",  # type: ignore[arg-type]
        actors=(actor,),
    )
    truth = truth_for_crowded_world(world)
    assert len(truth) == 1
    assert truth[0].direction == "entry"


def test_inside_edge_entry_can_excursion_center_before_left_return() -> None:
    actor = Actor(
        actor_id="edge-entry-excursion",
        scenario="inside_edge_entry_left",
        x=2.80,
        height=1.80,
        start_ms=200.0,
        end_ms=4_200.0,
        near_y_m=0.36,
        sweep_depth_m=0.12,
        retreat_x_m=0.90,
        retreat_y_m=0.72,
        entry_excursion_x_m=0.32,
        entry_excursion_y_m=1.05,
    )
    duration = actor.end_ms - actor.start_ms
    crossing = actor_state(actor, actor.start_ms + duration * 0.42)
    near = actor_state(actor, actor.start_ms + duration * 0.52)
    center = actor_state(actor, actor.start_ms + duration * 0.64)
    shoulder = actor_state(actor, actor.start_ms + duration * 0.72)
    returned = actor_state(actor, actor.start_ms + duration * 0.86)
    end = actor_state(actor, actor.end_ms)

    assert all(row is not None for row in (crossing, near, center, shoulder, returned, end))
    assert crossing[0][:2] == pytest.approx((2.80, 0.0))
    assert near[0][:2] == pytest.approx((2.75, 0.36))
    assert center[0][:2] == pytest.approx((3.12, 1.05))
    assert shoulder[0][0] == pytest.approx(2.976)
    assert shoulder[0][1] == pytest.approx(1.17)
    assert returned[0][:2] == pytest.approx((1.90, 0.72))
    assert end[0][:2] == pytest.approx((1.55, 1.17))


def test_inside_edge_entry_source_depth_is_opt_in_and_preserves_default() -> None:
    default = Actor(
        actor_id="default-entry",
        scenario="inside_edge_entry_left",
        x=2.70,
        height=1.75,
        start_ms=1000.0,
        end_ms=5000.0,
        near_y_m=0.14,
    )
    near_lens = Actor(
        actor_id="near-lens-entry",
        scenario="inside_edge_entry_left",
        x=2.70,
        height=1.75,
        start_ms=1000.0,
        end_ms=5000.0,
        near_y_m=0.14,
        entry_source_y_m=-0.24,
    )

    default_start = actor_state(default, default.start_ms)
    near_lens_start = actor_state(near_lens, near_lens.start_ms)
    assert default_start is not None
    assert near_lens_start is not None
    assert default_start[0][1] == pytest.approx(-1.45)
    assert near_lens_start[0][1] == pytest.approx(-0.24)

    crossing_ms = near_lens.start_ms + 0.42 * (near_lens.end_ms - near_lens.start_ms)
    crossing = actor_state(near_lens, crossing_ms)
    assert crossing is not None
    assert crossing[0][1] == pytest.approx(0.0)

    default_near_ms = default.start_ms + 0.56 * (default.end_ms - default.start_ms)
    custom_near_ms = near_lens.start_ms + 0.56 * (near_lens.end_ms - near_lens.start_ms)
    default_near = actor_state(default, default_near_ms)
    custom_near = actor_state(near_lens, custom_near_ms)
    assert default_near is not None
    assert custom_near is not None
    assert default_near[0][1] == pytest.approx(0.26)
    assert custom_near[0][1] == pytest.approx(0.14)


def test_visibility_profile_defaults_open_and_supports_camera_half_spaces() -> None:
    profile = SyntheticVisibilityProfile(outside_max_center_y_m=-0.2)

    assert profile.allows("inside", 4.0)
    assert profile.allows("outside", -0.3)
    assert not profile.allows("outside", -0.1)
    with pytest.raises(ValueError, match="minimum"):
        SyntheticVisibilityProfile(
            outside_min_center_y_m=0.2,
            outside_max_center_y_m=-0.2,
        )


def test_active_reconstruction_hard_negatives_never_cross_partition() -> None:
    inside = Actor(
        actor_id="inside-negative",
        scenario="inside_camera_sweep_retreat_left",
        x=2.95,
        height=1.74,
        start_ms=200.0,
        end_ms=5_000.0,
        near_y_m=0.35,
        sweep_width_m=0.35,
        retreat_x_m=1.70,
        retreat_y_m=1.20,
    )
    outside = Actor(
        actor_id="outside-negative",
        scenario="outside_wide_passby",
        x=2.35,
        height=1.74,
        start_ms=200.0,
        end_ms=5_000.0,
        near_y_m=-0.75,
        sweep_width_m=3.50,
        sweep_depth_m=0.20,
    )
    for actor, side in ((inside, "inside"), (outside, "outside")):
        states = [
            actor_state(actor, actor.start_ms + (actor.end_ms - actor.start_ms) * index / 100)
            for index in range(101)
        ]
        assert all(state is not None for state in states)
        ys = [state[0][1] for state in states]
        if side == "inside":
            assert min(ys) > 0.0
        else:
            assert max(ys) < 0.0

    world = CrowdedWorld(
        world_id="hard-negative-world",
        split="unit",
        seed=920,
        pattern="reconstruction",  # type: ignore[arg-type]
        actors=(inside, outside),
    )
    assert truth_for_crowded_world(world) == []


def test_inside_camera_approach_return_stays_inside_and_grows_toward_camera() -> None:
    actor = Actor(
        actor_id="inside-approach-negative",
        scenario="inside_camera_approach_return_left",
        x=3.00,
        height=1.82,
        start_ms=200.0,
        end_ms=4_200.0,
        near_y_m=0.38,
        sweep_width_m=0.85,
        sweep_depth_m=0.12,
        retreat_x_m=0.42,
        retreat_y_m=0.72,
    )
    duration = actor.end_ms - actor.start_ms
    start = actor_state(actor, actor.start_ms)
    center = actor_state(actor, actor.start_ms + duration * 0.50)
    shoulder = actor_state(actor, actor.start_ms + duration * 0.72)
    end = actor_state(actor, actor.end_ms)

    assert all(row is not None for row in (start, center, shoulder, end))
    assert start[0][:2] == pytest.approx((2.15, 0.72))
    assert center[0][:2] == pytest.approx((3.00, 0.84))
    assert shoulder[0][0] == pytest.approx(2.9328)
    assert shoulder[0][1] == pytest.approx(0.5184)
    assert end[0][:2] == pytest.approx((2.58, 0.38))

    states = [
        actor_state(actor, actor.start_ms + duration * index / 100)
        for index in range(101)
    ]
    assert all(state is not None for state in states)
    assert min(state[0][1] for state in states) > 0.0

    world = CrowdedWorld(
        world_id="inside-approach-negative-world",
        split="unit",
        seed=922,
        pattern="reconstruction",  # type: ignore[arg-type]
        actors=(actor,),
    )
    assert truth_for_crowded_world(world) == []


def test_inside_camera_approach_then_exit_preserves_early_inside_shape_and_crosses_once() -> None:
    actor = Actor(
        actor_id="inside-approach-then-exit",
        scenario="inside_camera_approach_then_exit_left",
        x=2.92,
        height=1.82,
        start_ms=200.0,
        end_ms=5_200.0,
        near_y_m=0.38,
        sweep_width_m=0.85,
        sweep_depth_m=0.12,
        retreat_x_m=0.42,
        retreat_y_m=0.72,
        exit_crossing_offset_x_m=0.14,
    )
    duration = actor.end_ms - actor.start_ms
    early = [
        actor_state(actor, actor.start_ms + duration * fraction)
        for fraction in (0.0, 0.18, 0.38, 0.55, 0.72)
    ]
    crossing = actor_state(actor, actor.start_ms + duration * 0.88)
    outside = actor_state(actor, actor.end_ms)

    assert all(row is not None for row in (*early, crossing, outside))
    assert min(row[0][1] for row in early) > 0.0
    assert early[0][0][:2] == pytest.approx((2.07, 0.72))
    assert early[2][0][:2] == pytest.approx((2.92, 0.84))
    assert early[-1][0][:2] == pytest.approx((2.50, 0.38))
    assert crossing[0][1] == pytest.approx(0.0)
    assert outside[0][1] < 0.0

    world = CrowdedWorld(
        world_id="inside-approach-then-exit-world",
        split="unit",
        seed=923,
        pattern="reconstruction",  # type: ignore[arg-type]
        actors=(actor,),
    )
    truth = truth_for_crowded_world(world)
    assert len(truth) == 1
    assert truth[0].direction == "exit"
    assert truth[0].timestamp_ms == pytest.approx(actor.start_ms + duration * 0.88, abs=2.0)


def _two_actor_world() -> CrowdedWorld:
    return CrowdedWorld(
        world_id="unit-two-actor-pose",
        split="unit",
        seed=918,
        pattern="simultaneous_entries",  # type: ignore[arg-type]
        actors=(
            Actor(
                actor_id="actor-left",
                scenario="entry",
                x=2.00,
                height=1.70,
                start_ms=200.0,
                end_ms=3_800.0,
            ),
            Actor(
                actor_id="actor-right",
                scenario="entry",
                x=2.62,
                height=1.82,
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


def test_pose_candidate_uses_one_physical_frame_for_box_and_joints(monkeypatch) -> None:
    from pipeline.passage.training import synthetic

    world = _world()
    cameras = installed_research_cameras()
    observer = SyntheticPoseObserver(world, cameras=cameras)
    direct = SyntheticPoseObserver(world, cameras=cameras)
    frames = []

    def physical_frame(*args, **kwargs):
        frame = articulated_actor_frame(*args, **kwargs)
        frames.append(frame)
        return frame

    monkeypatch.setattr(synthetic, "articulated_actor_frame", physical_frame)
    query = dict(role="outside", actor_id="actor-1", timestamp_ms=800.0)
    candidate = observer.candidate(**query)
    assert candidate is not None
    [frame] = frames
    projection = synthetic.project_visible_body(cameras["outside"], frame.surface_points, observer.scene)
    assert candidate[2] == direct.observe(**query, bbox=projection.bbox)


def test_passage_camera_pitch_uncertainty_is_deterministic_and_nonlevel() -> None:
    cameras = installed_research_cameras()
    first = camera_pitch_variants(cameras, world_seed=917)
    second = camera_pitch_variants(cameras, world_seed=917)

    assert first == second
    assert any(abs(camera.forward[2]) > 1e-6 for camera in first.values())
    for role, camera in first.items():
        low, high = CAMERA_PITCH_ENVELOPE_DEG[role]
        pitch = math.degrees(math.asin(camera.forward[2]))
        assert low <= pitch <= high
        assert "uncalibrated" in camera.hfov_source


def test_passage_runtime_observations_keep_pose_but_strip_actor_identity() -> None:
    world = _world()
    cameras = installed_research_cameras()
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=30.0,
    )

    first_observations, first_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
    )
    second_observations, second_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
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


def test_bbox_only_replay_preserves_tracker_lifecycle_without_pose_work() -> None:
    world = _world()
    cameras = installed_research_cameras()
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=30.0,
    )
    full, full_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
    )
    bbox_only, bbox_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
        include_pose=False,
    )

    def lifecycle(rows):
        return [
            (
                row["slot_id"],
                row["local_track_id"],
                row["frame_index"],
                row["timestamp_ms"],
                row["bbox"],
                row["detection_confidence"],
            )
            for row in rows
        ]

    assert lifecycle(bbox_only) == lifecycle(full)
    assert bbox_labels == full_labels
    assert all(
        all(point == [0.0, 0.0, 0.0] for point in row["pose_keypoints"])
        for row in bbox_only
    )


def test_passage_cadence_stress_happens_before_tracktrack_and_keeps_real_time() -> None:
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

    baseline_observations, _baseline_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
    )
    first_observations, first_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
        cadence_profile=profile,
    )
    second_observations, second_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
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


def test_synthetic_replay_uses_actual_tracktrack_retirement_not_last_observation() -> None:
    world = _world()
    cameras = installed_research_cameras()
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=30.0,
    )
    no_gaps = SyntheticCadenceProfile(
        gap_start_probability=0.0,
        gap_min_ms=0.0,
        gap_max_ms=0.0,
    )

    tape, _labels = runtime_track_replay(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
        cadence_profile=no_gaps,
    )

    retired = [boundary for boundary in tape.boundaries if boundary.kind == "retired"]
    assert retired
    assert not [boundary for boundary in tape.boundaries if boundary.kind == "censored"]
    last_by_track: dict[tuple[str, int], float] = {}
    for observation in tape.observations:
        key = (str(observation["slot_id"]), int(observation["local_track_id"]))
        last_by_track[key] = max(
            last_by_track.get(key, float("-inf")),
            float(observation["timestamp_ms"]),
        )
    assert all(
        boundary.timestamp_ms > last_by_track[(boundary.slot_id, boundary.local_track_id)]
        for boundary in retired
        if (boundary.slot_id, boundary.local_track_id) in last_by_track
    )


def test_synthetic_clip_boundary_is_censored_when_retirement_is_not_observed() -> None:
    world = _world()
    cameras = installed_research_cameras()
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=30.0,
    )
    tape, _labels = runtime_track_replay(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
        cadence_profile=SyntheticCadenceProfile(
            gap_start_probability=0.0,
            gap_min_ms=0.0,
            gap_max_ms=0.0,
        ),
        retire_tracks=False,
    )

    censored = [boundary for boundary in tape.boundaries if boundary.kind == "censored"]
    retired_keys = {
        (boundary.slot_id, boundary.local_track_id)
        for boundary in tape.boundaries
        if boundary.kind == "retired"
    }
    assert censored
    assert all(
        (boundary.slot_id, boundary.local_track_id) not in retired_keys
        for boundary in censored
    )


def test_detector_artifact_stage_can_force_duplicate_and_merged_rows_before_tracktrack() -> None:
    camera = installed_research_cameras()["inside"]
    rows = np.asarray(
        [
            [400, 200, 700, 900, 0.90, 0.0],
            [450, 220, 750, 920, 0.88, 0.0],
        ],
        dtype=np.float32,
    )
    overlaps = [{"fraction": 0.0}, {"fraction": 0.0}]

    merged, _actors, _overlaps, sources = _detector_artifacts(
        rows,
        ["actor-a", "actor-b"],
        overlaps,
        world_seed=1,
        role="inside",
        frame_index=1,
        camera=camera,
        profile=SyntheticDetectorArtifactProfile(
            duplicate_probability=0.0,
            merge_probability=1.0,
            duplicate_jitter_fraction=0.0,
            merge_min_iou=0.01,
        ),
    )
    assert len(merged) == 1
    assert set(sources[0]) == {"actor-a", "actor-b"}

    duplicated, _actors, _overlaps, sources = _detector_artifacts(
        rows[:1],
        ["actor-a"],
        overlaps[:1],
        world_seed=1,
        role="inside",
        frame_index=1,
        camera=camera,
        profile=SyntheticDetectorArtifactProfile(
            duplicate_probability=1.0,
            merge_probability=0.0,
            duplicate_jitter_fraction=0.01,
            merge_min_iou=0.01,
        ),
    )
    assert len(duplicated) == 2
    assert sources == [("actor-a",), ("actor-a",)]


def test_detector_merge_burst_persists_for_the_same_overlapping_pair() -> None:
    camera = installed_research_cameras()["inside"]
    rows = np.asarray(
        [
            [400, 200, 700, 900, 0.90, 0.0],
            [450, 220, 750, 920, 0.88, 0.0],
        ],
        dtype=np.float32,
    )
    profile = SyntheticDetectorArtifactProfile(
        merge_probability=0.01,
        merge_min_iou=0.01,
        merge_burst_min_frames=3,
        merge_burst_max_frames=3,
    )
    state = _DetectorArtifactState(
        random.Random(7),
        merge_remaining=2,
        merge_sources=("actor-a", "actor-b"),
    )

    merged, _actors, _overlaps, sources = _detector_artifacts(
        rows,
        ["actor-a", "actor-b"],
        [{"fraction": 0.0}, {"fraction": 0.0}],
        world_seed=1,
        role="inside",
        frame_index=2,
        camera=camera,
        profile=profile,
        state=state,
    )

    assert len(merged) == 1
    assert set(sources[0]) == {"actor-a", "actor-b"}
    assert state.merge_remaining == 1
    assert state.merge_sources == ("actor-a", "actor-b")


def test_wrong_person_pose_payload_still_goes_through_production_pose_matcher() -> None:
    world = _two_actor_world()
    cameras = installed_research_cameras()
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=30.0,
    )
    common = dict(
        full_dropout_probability=0.0,
        base_joint_dropout_probability=0.0,
        small_person_dropout_weight=0.0,
        overlap_dropout_weight=0.0,
        coordinate_jitter_bbox_fraction=0.0,
        confidence_jitter=0.0,
        overlap_confidence_penalty=0.0,
        candidate_box_jitter_fraction=0.0,
        left_right_swap_probability=0.0,
        confidently_wrong_joint_probability=0.0,
    )
    no_gaps = SyntheticCadenceProfile(
        gap_start_probability=0.0,
        gap_min_ms=0.0,
        gap_max_ms=0.0,
    )
    baseline, baseline_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
        pose_profile=SyntheticPoseProfile(
            **common,
            candidate_keypoint_permutation_probability=0.0,
        ),
        cadence_profile=no_gaps,
    )
    wrong, wrong_labels = _runtime_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
        pose_profile=SyntheticPoseProfile(
            **common,
            candidate_keypoint_permutation_probability=1.0,
        ),
        cadence_profile=no_gaps,
    )

    baseline_by_key = {
        (row["slot_id"], row["local_track_id"], row["frame_index"]): row
        for row in baseline
    }
    wrong_by_key = {
        (row["slot_id"], row["local_track_id"], row["frame_index"]): row
        for row in wrong
    }
    common_keys = baseline_by_key.keys() & wrong_by_key.keys()
    assert common_keys
    assert any(
        baseline_by_key[key]["bbox"] == wrong_by_key[key]["bbox"]
        and baseline_by_key[key]["pose_keypoints"] != wrong_by_key[key]["pose_keypoints"]
        for key in common_keys
    )
    assert [label["actor_id"] for label in baseline_labels] == [
        label["actor_id"] for label in wrong_labels
    ]



def test_ordinary_defaults_do_not_invent_unmeasured_failure_rates() -> None:
    pose = SyntheticPoseProfile()
    detector = SyntheticDetectorArtifactProfile()
    cadence = SyntheticCadenceProfile()

    assert pose.name == "yolo_visibility_semantics_v4"
    assert pose.base_joint_dropout_probability == 0.0
    assert pose.small_person_dropout_weight == 0.0
    assert pose.overlap_dropout_weight == 0.0
    assert pose.face_dropout_multiplier == 1.0
    assert pose.unprojectable_joint_confidence == 0.001
    assert pose.coordinate_jitter_bbox_fraction == 0.0
    assert pose.confidence_base == 0.76
    assert pose.confidence_size_gain == 0.16
    assert pose.track_confidence_jitter == 0.12
    assert pose.confidence_jitter == 0.14
    assert pose.candidate_box_jitter_fraction == 0.0
    assert pose.left_right_swap_probability == 0.0
    assert pose.confidently_wrong_joint_probability == 0.0
    assert pose.candidate_keypoint_permutation_probability == 0.0
    assert pose.image_bounded_joint_confidence is True
    assert detector.duplicate_probability == 0.0
    assert detector.merge_probability == 0.0
    assert cadence.gap_start_probability == 0.0


def test_pose_candidate_keeps_low_visibility_joints_instead_of_zeroing_them() -> None:
    world = _world()
    cameras = installed_research_cameras()
    observer = SyntheticPoseObserver(
        world,
        cameras=cameras,
        profile=SyntheticPoseProfile(
            full_dropout_probability=0.0,
            confidence_jitter=0.0,
            overlap_confidence_penalty=0.0,
        ),
    )

    pose = observer.observe(
        role="inside",
        actor_id="actor-1",
        timestamp_ms=1_900.0,
        bbox=(0.0, 200.0, 700.0, 1080.0),
    )

    assert len(pose) == len(COCO_KEYPOINT_NAMES)
    assert all(float(point[2]) > 0.0 for point in pose)


def test_all_named_motion_stresses_produce_coherent_articulated_bodies() -> None:
    actor = _world().actors[0]
    for style in MOTION_STRESS_STYLES:
        frame = articulated_actor_frame(actor, timestamp_ms=1_900.0, style=style)
        assert frame is not None, style.name
        assert len(frame.keypoints) == len(COCO_KEYPOINT_NAMES), style.name
        assert len(frame.surface_points) > len(frame.keypoints), style.name
        assert all(math.isfinite(value) for point in frame.keypoints for value in point), style.name


def test_forced_motion_style_round_trips_from_detector_stream_into_pose_replay() -> None:
    world = _world()
    cameras = installed_research_cameras()
    t_pose = next(style for style in MOTION_STRESS_STYLES if style.name == "t_pose")
    stream = generate_passage_detection_stream(
        world,
        cameras=cameras,
        scene=Scene(),
        fps=15.0,
        motion_styles={"actor-1": t_pose},
    )

    assert stream["motion_styles"]["actor-1"]["name"] == "t_pose"
    tape, _labels = runtime_track_replay(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(Path("pipeline/tracking/tracktrack.yaml")),
        pose_profile=SyntheticPoseProfile(
            full_dropout_probability=0.0,
            base_joint_dropout_probability=0.0,
            small_person_dropout_weight=0.0,
            overlap_dropout_weight=0.0,
            coordinate_jitter_bbox_fraction=0.0,
            confidence_jitter=0.0,
            overlap_confidence_penalty=0.0,
            candidate_box_jitter_fraction=0.0,
        ),
        cadence_profile=SyntheticCadenceProfile(),
        retire_tracks=False,
    )

    assert tape.observations
    assert any(
        any(float(point[2]) > 0.0 for point in observation["pose_keypoints"])
        for observation in tape.observations
    )


def test_left_right_and_confidently_wrong_joint_modes_are_forced_stresses() -> None:
    world = _world()
    cameras = installed_research_cameras()
    bbox = (650.0, 180.0, 1150.0, 1050.0)
    common = dict(
        full_dropout_probability=0.0,
        base_joint_dropout_probability=0.0,
        small_person_dropout_weight=0.0,
        overlap_dropout_weight=0.0,
        coordinate_jitter_bbox_fraction=0.0,
        confidence_jitter=0.0,
        overlap_confidence_penalty=0.0,
        candidate_box_jitter_fraction=0.0,
        candidate_keypoint_permutation_probability=0.0,
    )
    baseline = SyntheticPoseObserver(
        world, cameras=cameras, profile=SyntheticPoseProfile(**common)
    ).observe(
        role="outside", actor_id="actor-1", timestamp_ms=900.0, bbox=bbox
    )
    swapped = SyntheticPoseObserver(
        world,
        cameras=cameras,
        profile=SyntheticPoseProfile(**common, left_right_swap_probability=1.0),
    ).observe(
        role="outside", actor_id="actor-1", timestamp_ms=900.0, bbox=bbox
    )
    wrong = SyntheticPoseObserver(
        world,
        cameras=cameras,
        profile=SyntheticPoseProfile(**common, confidently_wrong_joint_probability=1.0),
    ).observe(
        role="outside", actor_id="actor-1", timestamp_ms=900.0, bbox=bbox
    )

    assert swapped[5] == baseline[6]
    assert swapped[6] == baseline[5]
    assert wrong != baseline
    assert any(float(point[2]) >= 0.72 for point in wrong)
