from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json

import pytest

from smartcampus.passage.training.failure_reconstruction import (
    build_failure_spec, generate_family, spec_from_review,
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


def test_speed_changes_traversal_and_truth_consistently():
    from smartcampus.passage.training.curriculum import _truth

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


def test_generated_family_runs_through_production_tracker_and_pose_matching():
    from smartcampus.passage.training.train import samples_for_world

    spec = _spec()
    spec["synthetic_family"]["generator"]["actors"][0]["motion_style"] = "run"
    item = next(generate_family(spec, count=1, split="smoke", base_seed=42))
    result = samples_for_world(item)
    assert result.runtime_samples
    assert all(sample.features.shape[1] == 80 for sample in result.runtime_samples)
    assert all(sample.family == "reconstruction:fast-exit" for sample in result.runtime_samples)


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
    from smartcampus.passage.training.failure_reconstruction import load_family_specs
    spec = _spec()
    spec["synthetic_family"]["generator"]["pose"] = {
        "full_dropout_burst_min_frames": [1, 2], "full_dropout_burst_max_frames": [3, 5]}
    (tmp_path / "family.json").write_text(json.dumps(spec))
    loaded = load_family_specs([tmp_path])
    item = next(generate_family(loaded[0], count=1, split="unit", base_seed=3))
    assert isinstance(item.observation_options["pose"]["full_dropout_burst_min_frames"], int)
    with pytest.raises(ValueError, match="unique"):
        load_family_specs([tmp_path, tmp_path / "family.json"])
