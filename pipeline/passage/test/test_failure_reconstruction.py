from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

from pipeline.passage.training.failure_reconstruction import (
    build_failure_spec,
    generate_family,
    load_family_specs,
    spec_from_review,
)


def test_failure_spec_keeps_truth_out_of_runtime_inputs() -> None:
    spec = build_failure_spec(
        case_id="real-fn-001",
        source="recording/session-1",
        failure_type="false_negative",
        truth="crossing",
        camera_role="both",
        start_ms=1000.0,
        end_ms=2400.0,
        notes="fast diagonal crossing",
    )

    assert spec["real_evidence"]["truth"] == "crossing"
    forbidden = spec["observation_contract"]["runtime_inputs_must_not_include"]
    assert "real truth label" in forbidden
    assert spec["synthetic_family"]["status"] == "needs_reconstruction"
    axes = spec["synthetic_family"]["variation_axes"]
    assert "speed_m_s" in axes
    assert "motion_style/gait" in axes


def test_failure_spec_rejects_backwards_interval() -> None:
    try:
        build_failure_spec(
            case_id="bad",
            source="recording",
            failure_type="false_positive",
            truth="no_crossing",
            camera_role="inside",
            start_ms=2000.0,
            end_ms=1000.0,
            notes=None,
        )
    except ValueError as exc:
        assert "end_ms" in str(exc)
    else:
        raise AssertionError("backwards interval must fail")


def _spec():
    spec = build_failure_spec(case_id="fast-exit", source="review-only-real-session",
                              failure_type="false_negative", truth="crossing", camera_role="both",
                              start_ms=1000, end_ms=2000, notes="running exit")
    spec["synthetic_family"]["generator"]["actors"][0]["scenario"] = "exit"
    return spec


def test_family_is_reproducible_diverse_and_split_independent():
    spec = _spec()
    train = list(generate_family(spec, count=100, split="train", base_seed=7))
    again = list(generate_family(spec, count=100, split="train", base_seed=7))
    evaluation = list(generate_family(spec, count=100, split="eval", base_seed=7))
    assert [asdict(item) for item in train] == [asdict(item) for item in again]
    assert not {item.world.seed for item in train} & {item.world.seed for item in evaluation}
    assert len({item.world.actors[0].height for item in train}) == 100
    assert "run" in {item.observation_options["motion_styles"]["actor-0"] for item in train}


def test_real_labels_and_rows_never_supply_synthetic_observations():
    spec = _spec()
    changed = deepcopy(spec)
    changed["real_evidence"] = {"truth": "no_crossing", "boxes": [[0, 0, 1, 1]], "source": "elsewhere"}
    build = lambda value: [asdict(item) for item in generate_family(value, count=2, split="train", base_seed=3)]
    assert build(spec) == build(changed)
    changed["synthetic_family"]["generator"]["recorded_boxes"] = []
    with pytest.raises(ValueError, match="unknown generator fields"):
        build(changed)


def test_persistent_outside_and_independent_inside_emergence_never_cross_partition():
    """Protect the physical truth of the synthetic false-orphan control."""
    from pipeline.passage.training.curriculum import _truth
    from pipeline.passage.training.worlds import actor_state

    path = (Path(__file__).resolve().parents[1] / "training/reconstructions"
            / "persistent_outside_inside_emergence_negative.json")
    spec = load_family_specs([path])[0]
    for seed in (2026111095, 2026111096):
        worlds = list(generate_family(spec, count=8, split="mechanism-contract", base_seed=seed))
        assert len(worlds) == 8
        for item in worlds:
            assert not _truth(item.world)
            assert item.observation_options["fps"] == 15.0
            outside, inside = item.world.actors
            for actor, expected_sign in ((outside, -1), (inside, 1)):
                for fraction in range(17):
                    timestamp = actor.start_ms + (actor.end_ms - actor.start_ms) * fraction / 16
                    state = actor_state(actor, timestamp)
                    assert state is not None
                    assert state[0][1] * expected_sign > 0


def test_persistent_outside_with_true_entry_has_real_crossing_and_static_background():
    """Prevent a positive control becoming an mislabeled lookalike negative."""
    from pipeline.passage.training.curriculum import _truth
    from pipeline.passage.training.worlds import actor_state

    path = (Path(__file__).resolve().parents[1] / "training/reconstructions"
            / "persistent_outside_real_entry_positive.json")
    spec = load_family_specs([path])[0]
    for seed in (2026111111, 2026111112):
        for item in generate_family(spec, count=8, split="paired-positive-physical", base_seed=seed):
            events = _truth(item.world)
            assert len(events) == 1 and events[0].direction == "entry"
            assert item.observation_options["fps"] == 15.0
            outside, entrant = item.world.actors
            outside_y = []
            entrant_y = []
            for fraction in range(33):
                for actor, positions in ((outside, outside_y), (entrant, entrant_y)):
                    ms = actor.start_ms + (actor.end_ms - actor.start_ms) * fraction / 32
                    state = actor_state(actor, ms)
                    assert state is not None
                    positions.append(state[0][1])
            assert max(outside_y) < 0
            assert min(entrant_y) < 0 < max(entrant_y)


def test_speed_changes_traversal_and_truth_consistently():
    from pipeline.passage.training.curriculum import _truth

    spec = _spec()
    actor = spec["synthetic_family"]["generator"]["actors"][0]
    actor.update(speed_m_s=1.0, start_ms=300.0, x=2.35)
    slow = next(generate_family(spec, count=1, split="unit", base_seed=4))
    actor["speed_m_s"] = 2.0
    fast = next(generate_family(spec, count=1, split="unit", base_seed=4))
    a, b = slow.world.actors[0], fast.world.actors[0]
    assert b.end_ms - b.start_ms == pytest.approx((a.end_ms - a.start_ms) / 2)
    assert len(_truth(slow.world)) == len(_truth(fast.world)) == 1
    assert _truth(fast.world)[0].timestamp_ms - b.start_ms == pytest.approx(
        (_truth(slow.world)[0].timestamp_ms - a.start_ms) / 2)


def test_hidden_exit_prefix_retreat_matches_visible_exit_without_crossing():
    from pipeline.passage.training.curriculum import _truth
    from pipeline.passage.training.failure_reconstruction import actor_at_speed
    from pipeline.passage.training.worlds import Actor, CrowdedWorld, actor_state

    base = dict(actor_id="actor-0", x=2.35, height=1.72, start_ms=700.0)
    exit_actor = actor_at_speed(Actor(scenario="exit", **base), 0.58)
    retreat_actor = actor_at_speed(
        Actor(scenario="hidden_exit_prefix_retreat", **base),
        0.58,
    )

    assert retreat_actor.end_ms == pytest.approx(exit_actor.end_ms, abs=0.1)
    duration = exit_actor.end_ms - exit_actor.start_ms
    for fraction in (0.0, 0.08, 0.16, 0.20, 0.25):
        timestamp_ms = exit_actor.start_ms + fraction * duration
        exit_state = actor_state(exit_actor, timestamp_ms)
        retreat_state = actor_state(retreat_actor, timestamp_ms)
        assert exit_state is not None and retreat_state is not None
        assert retreat_state[0] == pytest.approx(exit_state[0], abs=1e-8)

    for fraction in (0.25, 0.50, 0.75, 1.0):
        timestamp_ms = retreat_actor.start_ms + fraction * (
            retreat_actor.end_ms - retreat_actor.start_ms
        )
        state = actor_state(retreat_actor, timestamp_ms)
        assert state is not None
        assert state[0][1] > 0.0

    world = CrowdedWorld(
        world_id="hidden-prefix",
        split="unit",
        seed=1,
        pattern="reconstruction",
        actors=(retreat_actor,),
    )
    assert _truth(world) == []


def test_hidden_entry_prefix_retreat_matches_visible_near_jamb_entry_without_crossing():
    from pipeline.passage.training.curriculum import _truth
    from pipeline.passage.training.failure_reconstruction import actor_at_speed
    from pipeline.passage.training.worlds import Actor, CrowdedWorld, actor_state

    base = dict(actor_id="actor-0", x=2.83, height=1.72, start_ms=500.0)
    entry_actor = actor_at_speed(Actor(scenario="near_jamb_entry", **base), 1.1)
    retreat_actor = actor_at_speed(
        Actor(scenario="hidden_entry_prefix_retreat", **base),
        1.1,
    )

    assert retreat_actor.end_ms == pytest.approx(entry_actor.end_ms, abs=0.1)
    duration = entry_actor.end_ms - entry_actor.start_ms
    for fraction in (0.0, 0.20, 0.40, 0.4375):
        timestamp_ms = entry_actor.start_ms + fraction * duration
        entry_state = actor_state(entry_actor, timestamp_ms)
        retreat_state = actor_state(retreat_actor, timestamp_ms)
        assert entry_state is not None and retreat_state is not None
        assert retreat_state[0] == pytest.approx(entry_state[0], abs=1e-8)

    for fraction in (0.0, 0.4375, 0.50, 0.75, 1.0):
        timestamp_ms = retreat_actor.start_ms + fraction * (
            retreat_actor.end_ms - retreat_actor.start_ms
        )
        state = actor_state(retreat_actor, timestamp_ms)
        assert state is not None
        assert state[0][1] < 0.0

    world = CrowdedWorld(
        world_id="hidden-entry-prefix",
        split="unit",
        seed=1,
        pattern="reconstruction",
        actors=(retreat_actor,),
    )
    assert _truth(world) == []


def test_inside_entry_suffix_matches_visible_near_jamb_entry_without_crossing():
    from pipeline.passage.training.curriculum import _truth
    from pipeline.passage.training.failure_reconstruction import actor_at_speed
    from pipeline.passage.training.worlds import Actor, CrowdedWorld, actor_state

    base = dict(actor_id="actor-0", x=2.83, height=1.72, start_ms=500.0)
    entry_actor = actor_at_speed(Actor(scenario="near_jamb_entry", **base), 1.1)
    suffix_actor = actor_at_speed(Actor(scenario="inside_entry_suffix", **base), 1.1)

    assert suffix_actor.end_ms == pytest.approx(entry_actor.end_ms, abs=0.1)
    duration = entry_actor.end_ms - entry_actor.start_ms
    for fraction in (0.5625, 0.60, 0.80, 1.0):
        timestamp_ms = entry_actor.start_ms + fraction * duration
        entry_state = actor_state(entry_actor, timestamp_ms)
        suffix_state = actor_state(suffix_actor, timestamp_ms)
        assert entry_state is not None and suffix_state is not None
        assert suffix_state[0] == pytest.approx(entry_state[0], abs=1e-8)

    for fraction in (0.0, 0.25, 0.50, 0.5625, 0.75, 1.0):
        timestamp_ms = suffix_actor.start_ms + fraction * (
            suffix_actor.end_ms - suffix_actor.start_ms
        )
        state = actor_state(suffix_actor, timestamp_ms)
        assert state is not None
        assert state[0][1] > 0.0

    world = CrowdedWorld(
        world_id="inside-entry-suffix",
        split="unit",
        seed=1,
        pattern="reconstruction",
        actors=(suffix_actor,),
    )
    assert _truth(world) == []


def test_short_gap_entry_counterfactual_is_runtime_observation_equivalent():
    from pipeline.passage.training.train import samples_for_world
    from pipeline.passage.training.worlds import truth_for_crowded_world

    positive_spec = json.loads(
        Path("pipeline/passage/training/reconstructions/p034_short_gap_entry_positive_control.json")
        .read_text(encoding="utf-8")
    )
    negative_spec = json.loads(
        Path(
            "pipeline/passage/training/reconstructions/"
            "p034_short_gap_entry_observation_matched_negative.json"
        ).read_text(encoding="utf-8")
    )
    positive = next(generate_family(positive_spec, count=1, split="p034-unit-pos", base_seed=20272360))
    negative = next(generate_family(negative_spec, count=1, split="p034-unit-neg", base_seed=20272360))
    negative = replace(negative, world=replace(negative.world, seed=positive.world.seed))

    assert len(truth_for_crowded_world(positive.world)) == 1
    assert truth_for_crowded_world(negative.world) == []

    positive_build = samples_for_world(positive, include_pose=True)
    negative_build = samples_for_world(negative, include_pose=True)
    assert positive_build.tape is not None
    assert negative_build.tape is not None
    assert positive_build.tape == negative_build.tape


def _threshold_pause(waypoints, *, return_inside=False, hide_outside=False):
    from pipeline.passage.training.crowded_worlds import generate_doorway_pause_worlds
    from pipeline.passage.training.curriculum import CurriculumWorld
    from pipeline.passage.training.train import _truth_events, samples_for_world

    # Same approach, departure, body, camera clocks and observation noise.
    world = generate_doorway_pause_worlds(6, split="pause-outside", base_seed=467503)[5]
    actor = world.actors[0]
    sign = 1 if return_inside else -1
    points = ((0, 1.45), (1300, .08), *waypoints, (8100, .08 * sign), (9400, 1.45 * sign))
    actor = replace(
        actor, end_ms=actor.start_ms + 9400,
        floor_trajectory=tuple((t / 9400, actor.x, y) for t, y in points),
    )
    options = {"fps": 30, "detector": {"difficult_confidence_scale": 1.}}
    if hide_outside:
        options["visibility"] = {"forced_actor_blackout_progress": (("outside", actor.actor_id, 0., 1.),)}
    item = CurriculumWorld("threshold-pause", replace(world, actors=(actor,)), options)
    return _truth_events(item), samples_for_world(item, start_observe_seconds=1.).tape


def test_blind_pause_can_hide_more_than_two_scoring_windows():
    from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS

    # No artificial camera blackout. Crossing before or after the pause is
    # invisible, even though the walk on each side is observed.
    (early,), before = _threshold_pause(((1400, -.035), (8000, -.035)))
    (late,), after = _threshold_pause(((1400, .035), (8000, .035)))
    assert early.direction == late.direction == "exit"
    assert late.timestamp_ms - early.timestamp_ms > 2 * DEFAULT_EVENT_ASSOCIATION_MS
    assert {r["camera_role"] for r in before.observations} == {"inside", "outside"}
    assert before == after


def test_visible_return_inside_does_not_prove_nobody_crossed():
    turn, same_side = _threshold_pause(((1400, .035), (8000, .035)), return_inside=True)
    # Walk 1.1 m into the hallway and back. Only outside visibility changes.
    hallway = ((.28 * 9400, -1.1), (.72 * 9400, -1.1))
    pair, visible = _threshold_pause(hallway, return_inside=True)
    hidden_pair, hidden = _threshold_pause(hallway, return_inside=True, hide_outside=True)
    assert not turn and pair == hidden_pair
    assert [event.direction for event in pair] == ["exit", "entry"]
    assert {r["camera_role"] for r in visible.observations} == {"inside", "outside"}
    assert {r["camera_role"] for r in hidden.observations} == {"inside"}
    assert same_side == hidden


def test_outside_exit_suffix_matches_real_exit_suffix_without_crossing():
    from pipeline.passage.training.curriculum import _truth
    from pipeline.passage.training.failure_reconstruction import actor_at_speed
    from pipeline.passage.training.worlds import Actor, CrowdedWorld, actor_state

    base = dict(actor_id="actor-0", x=2.35, height=1.72, start_ms=700.0)
    exit_actor = actor_at_speed(Actor(scenario="exit", **base), 0.58)
    suffix_actor = actor_at_speed(
        Actor(scenario="outside_exit_suffix", **base),
        0.58,
    )

    for suffix_fraction in (0.0, 0.25, 0.50, 0.75, 1.0):
        exit_fraction = 0.80 + 0.20 * suffix_fraction
        exit_timestamp = exit_actor.start_ms + exit_fraction * (
            exit_actor.end_ms - exit_actor.start_ms
        )
        suffix_timestamp = suffix_actor.start_ms + suffix_fraction * (
            suffix_actor.end_ms - suffix_actor.start_ms
        )
        exit_state = actor_state(exit_actor, exit_timestamp)
        suffix_state = actor_state(suffix_actor, suffix_timestamp)
        assert exit_state is not None and suffix_state is not None
        assert suffix_state[0] == pytest.approx(exit_state[0], abs=1e-8)
        assert suffix_state[0][1] < 0.0

    world = CrowdedWorld(
        world_id="outside-suffix",
        split="unit",
        seed=1,
        pattern="reconstruction",
        actors=(suffix_actor,),
    )
    assert _truth(world) == []


def test_generated_family_runs_through_production_tracker_and_pose_matching():
    from pipeline.passage.training.train import samples_for_world

    spec = _spec()
    spec["synthetic_family"]["generator"]["actors"][0]["motion_style"] = "run"
    item = next(generate_family(spec, count=1, split="smoke", base_seed=42))
    result = samples_for_world(item)
    assert result.runtime_samples
    assert all(sample.features.shape[1] == 80 for sample in result.runtime_samples)
    assert all(sample.family == "reconstruction:fast-exit" for sample in result.runtime_samples)


def test_reconstruction_family_can_vary_near_camera_path_and_effective_camera_domain():
    from pipeline.passage.training.train import samples_for_world

    spec = _spec()
    actor = spec["synthetic_family"]["generator"]["actors"][0]
    actor.update(
        scenario="inside_edge_exit_left",
        x=[2.3, 2.4],
        near_offset_x_m=[0.5, 0.6],
        near_y_m=[0.32, 0.4],
        sweep_width_m=[0.22, 0.32],
        sweep_depth_m=[0.03, 0.08],
        exit_crossing_offset_x_m=[0.45, 0.55],
        entry_excursion_x_m=[0.20, 0.45],
        entry_excursion_y_m=[0.80, 1.30],
        motion_style="backward",
    )
    spec["synthetic_family"]["generator"]["camera"] = {
        "inside_yaw_offset_deg": [-12.0, -8.0],
        "inside_pitch_deg": [8.0, 12.0],
        "inside_hfov_deg": [102.0, 108.0],
    }
    spec["synthetic_family"]["generator"]["visibility"] = {
        "outside_max_center_y_m": [-0.30, -0.10],
    }
    item = next(generate_family(spec, count=1, split="near-camera", base_seed=23))
    generated = item.world.actors[0]
    assert 0.5 <= generated.near_offset_x_m <= 0.6
    assert 0.32 <= generated.near_y_m <= 0.4
    assert 0.22 <= generated.sweep_width_m <= 0.32
    assert 0.45 <= generated.exit_crossing_offset_x_m <= 0.55
    assert 0.20 <= generated.entry_excursion_x_m <= 0.45
    assert 0.80 <= generated.entry_excursion_y_m <= 1.30
    assert set(item.observation_options["camera"]) == {
        "inside_yaw_offset_deg", "inside_pitch_deg", "inside_hfov_deg"
    }
    assert -0.30 <= item.observation_options["visibility"]["outside_max_center_y_m"] <= -0.10
    assert samples_for_world(item).runtime_samples


def test_reconstruction_family_supports_actor_specific_visibility_blackouts():
    spec = _spec()
    spec["synthetic_family"]["generator"]["visibility"] = {
        "forced_actor_blackout_progress": [
            ["inside", "actor-0", [0.24, 0.28], [0.36, 0.40]],
        ],
    }

    item = next(generate_family(spec, count=1, split="blackout", base_seed=31))
    blackouts = item.observation_options["visibility"]["forced_actor_blackout_progress"]

    assert len(blackouts) == 1
    role, actor_id, start, end = blackouts[0]
    assert role == "inside"
    assert actor_id == "actor-0"
    assert 0.24 <= start <= 0.28
    assert 0.36 <= end <= 0.40


def test_reconstruction_family_supports_approach_then_exit_continuation():
    from pipeline.passage.training.curriculum import _truth
    from pipeline.passage.training.train import samples_for_world

    spec = _spec()
    actor = spec["synthetic_family"]["generator"]["actors"][0]
    actor.update(
        scenario="inside_camera_approach_then_exit_left",
        x=[2.80, 3.00],
        near_y_m=[0.20, 0.48],
        retreat_x_m=[0.25, 0.65],
        retreat_y_m=[0.45, 0.95],
        sweep_width_m=[0.55, 1.05],
        sweep_depth_m=[0.02, 0.22],
        exit_crossing_offset_x_m=[0.05, 0.25],
        speed_m_s=[0.8, 1.8],
    )
    item = next(generate_family(spec, count=1, split="continuation", base_seed=24))
    generated = item.world.actors[0]
    truth = _truth(item.world)

    assert len(truth) == 1
    assert truth[0].direction == "exit"
    assert generated.start_ms < truth[0].timestamp_ms < generated.end_ms
    assert samples_for_world(item).runtime_samples


def test_review_import_requires_a_reviewed_finding(tmp_path):
    path = tmp_path / "review.json"
    finding = {"case_id": "fast-exit", "status": "unreviewed", "truth": "crossing",
               "failure_type": "false_negative", "start_seconds": 1.2, "end_seconds": 2.3}
    review = {"session": "session", "findings": [finding]}
    path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="reviewed"):
        spec_from_review(path, "fast-exit")
    finding["status"] = "reviewed"
    path.write_text(json.dumps(review))
    result = spec_from_review(path, "fast-exit")
    assert result["real_evidence"]["interval_ms"] == {"start": 1200, "end": 2300}
    assert result["real_evidence"]["review_sha256"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_invalid_speed_is_rejected(value):
    spec = _spec()
    spec["synthetic_family"]["generator"]["actors"][0]["speed_m_s"] = value
    with pytest.raises(ValueError):
        list(generate_family(spec, count=1, split="unit", base_seed=0))


def test_family_folder_loads_stably_and_profile_frame_counts_remain_integers(tmp_path):
    from pipeline.passage.training.failure_reconstruction import load_family_specs
    spec = _spec()
    spec["synthetic_family"]["generator"]["pose"] = {
        "full_dropout_burst_min_frames": [1, 2], "full_dropout_burst_max_frames": [3, 5]}
    (tmp_path / "family.json").write_text(json.dumps(spec))
    loaded = load_family_specs([tmp_path])
    item = next(generate_family(loaded[0], count=1, split="unit", base_seed=3))
    assert isinstance(item.observation_options["pose"]["full_dropout_burst_min_frames"], int)
    with pytest.raises(ValueError, match="unique"):
        load_family_specs([tmp_path, tmp_path / "family.json"])


def test_rejected_family_is_excluded_from_folder_and_rejected_when_explicit(tmp_path):
    good = _spec()
    rejected = deepcopy(good)
    rejected["case_id"] = "bad-geometry"
    rejected["synthetic_family"]["status"] = "rejected"
    (tmp_path / "good.json").write_text(json.dumps(good))
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(rejected))
    with pytest.warns(UserWarning, match="Skipped rejected"):
        assert load_family_specs([tmp_path]) == [good]
    with pytest.raises(ValueError, match="rejected.*bad-geometry"):
        load_family_specs([bad_path])
    with pytest.raises(ValueError, match="rejected.*bad-geometry"):
        list(generate_family(rejected, count=1, split="train", base_seed=0))
    (tmp_path / "good.json").unlink()
    with pytest.warns(UserWarning, match="Skipped rejected"), pytest.raises(ValueError, match="no usable"):
        load_family_specs([tmp_path])
