"""Frozen staged half-enrollment evaluation must not route from truth."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys

import numpy as np
import pytest

from pipeline.recognition import staged_half_eval
from pipeline.recognition.candidate_profiles import CAPTURE_CONTRACT
from pipeline.recognition.half_lifecycle import retention_evidence_encounters
from pipeline.recognition.staged_half_eval import (
    DEFAULT_CANDIDATE_PATH,
    StagedRules,
    load_full_registry_references,
    replay_staged_half_enrollment,
    rules_from_candidate,
)


RULES = StagedRules(
    full_match=0.64,
    provisional_match=0.64,
    mature_match=0.40,
    locked_match=0.64,
    margin=0.06,
    novelty_ceiling=0.28,
    norm_floor=20.0,
    consistency=0.60,
    provisional_creation_min=2,
    mature_min=3,
)


def _row(
    index: int,
    angle: float,
    *,
    encounter: str,
    norm: float = 25.0,
    view: str = "center",
) -> dict:
    vector = np.array(
        [math.cos(math.radians(angle)), math.sin(math.radians(angle))],
        dtype="<f4",
    )
    return {
        "capture_id": f"S{index:04d}",
        "encounter_id": encounter,
        "created_at": float(index),
        "capture_sequence": index,
        "embedding": vector.tobytes(),
        "embedding_dim": 2,
        "embedding_norm": norm,
        "backend_id": "test",
        "face_bbox_json": "[0,0,112,112]",
        "track_bbox_json": "[0,0,130,280]",
        "face_sha256": hashlib.sha256(str(index).encode()).hexdigest(),
        "quality_json": json.dumps(
            {
                "aligned_laplacian_var": 80,
                "aligned_mean_luma": 110,
                "aligned_min_half_luma": 110,
                "aligned_max_half_luma": 110,
                "aligned_black_clip_ratio": 0,
                "aligned_white_clip_ratio": 0,
                "aligned_chroma_noise_ratio": 0,
                "inter_eye_distance_px": 45,
                "capture_view": view,
                "capture_contract": CAPTURE_CONTRACT,
            }
        ),
    }


def _routing(result: dict) -> list[tuple[str, str | None, str]]:
    return [
        (row["encounter_id"], row["target"], row["reason"])
        for row in result["trace"]
    ]


def test_profile_batches_keep_exact_scores_and_clear_stale_members() -> None:
    from pipeline.recognition.half_lifecycle import _ReferenceGroups

    rng = np.random.default_rng(91)
    groups = _ReferenceGroups()
    expected = {}
    for key, count in (("c", 2), ("a", 2), ("b", 2), ("a", 5), ("b", 5), ("c", 5), ("a", 5)):
        refs = rng.standard_normal((count, 512), dtype=np.float32)
        groups.set(key, refs)
        expected[key] = refs
        for height in (1, 2, 5):
            query = rng.standard_normal((height, 512), dtype=np.float32)
            ranked = sorted(
                ((k, float((query @ v.T).max())) for k, v in expected.items()),
                key=lambda item: (-item[1], item[0]),
            )
            assert groups.top_two(query) == ranked[:2]
    assert groups.top_two(np.zeros((1, 512), dtype=np.float32)) == [("a", 0.0), ("b", 0.0)]


def test_replay_rechecks_changed_sources_and_pending_samples(monkeypatch) -> None:
    from pipeline.recognition import half_lifecycle as stage

    row = _row(1, 30, encounter="first")
    sample = {
        "source": (row["embedding"], row["quality_json"], row["face_bbox_json"]),
        "quality": stage.capture_quality(row),
        "embedding": stage.row_vector(row),
    }
    prepared = {row["capture_id"]: sample}
    with monkeypatch.context() as patch:
        patch.setattr(stage, "capture_quality", lambda _: pytest.fail("unchanged input decoded again"))
        vector, quality = stage._routing_sample(row, prepared)
        assert vector is sample["embedding"] and quality is sample["quality"]

    for changes in (
        {"quality_json": "{}"}, {"face_bbox_json": "[0,0,8,8]"},
        {"embedding": np.array([0, 1], dtype="<f4").tobytes()}, {"embedding_dim": 1},
    ):
        changed = {**row, **changes}
        vector, quality = stage._routing_sample(changed, prepared)
        fresh, expected = stage._routing_sample(changed, None)
        np.testing.assert_equal(vector, fresh)
        assert quality == expected
    sample.pop("source")
    sample["quality"] = {"eligible": False}
    np.testing.assert_equal(stage._routing_sample(row, prepared)[0], stage.row_vector(row))


def test_cached_rankings_follow_exact_queries_references_and_replacements() -> None:
    from pipeline.recognition.half_lifecycle import route_half_lifecycle

    _, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    cache = {}
    rows = [_row(i, 0, encounter="root") for i in (1, 2, 3)] + [
        _row(4, 0, encounter="lock"),
        _row(5, 45, encounter="support", view="left"),
        _row(6, 80, encounter="later", view="left"),
    ]

    def check(evidence, full):
        expected = route_half_lifecycle([evidence], full, rules=rules)
        actual = route_half_lifecycle([evidence], full, rules=rules, rank_cache=cache)
        assert actual == expected
        assert len(cache) <= 2 * len(expected["trace"])
        return actual["trace"][-1]["action"]

    assert check(rows, {}) == check(rows, {}) == "match_locked"
    # Same capture IDs and dimensions; either the query or an earlier view changes.
    assert check(rows[:-1] + [_row(6, 135, encounter="later")], {}) == "unresolved"
    assert check(rows[:4] + [_row(5, -45, encounter="support", view="left"), rows[5]], {}) == "unresolved"
    assert check(rows, {}) == "match_locked"
    assert check(rows[:4] + rows[5:], {}) == "unresolved"
    # Registry edits under the same route ID must also invalidate its scores.
    assert check(rows[:3], {"same": [np.array([0, 1], dtype=np.float32)]}) == "create_provisional"
    assert check(rows[:3], {"same": [np.array([1, 0], dtype=np.float32)]}) == "match_full"
    assert check(rows[:1], {}) == "unresolved"


def test_retention_evidence_protects_mature_and_lock_defining_encounters() -> None:
    rows = [
        _row(1, 0, encounter="mature-root"),
        _row(2, 0, encounter="mature-root"),
        _row(3, 0, encounter="mature-root"),
        _row(4, 60, encounter="possible-lock"),
        _row(5, 180, encounter="unrelated-single"),
        _row(6, 90, encounter="provisional-root"),
        _row(7, 90, encounter="provisional-root"),
        _row(8, 90, encounter="strict-mature-return"),
        _row(9, 90, encounter="strict-mature-return"),
        _row(10, 90, encounter="strict-mature-return"),
    ]

    assert retention_evidence_encounters(rows, rules=RULES) == {
        "mature-root",
        "possible-lock",
        "provisional-root",
        "strict-mature-return",
    }


def test_v4_reuse_only_consensus_does_not_expand_state_retention() -> None:
    rows = [
        _row(1, 0, encounter="provisional-root"),
        _row(2, 0, encounter="provisional-root"),
        _row(3, 52, encounter="consensus-return"),
        _row(4, 54, encounter="consensus-return"),
        _row(5, 120, encounter="unrelated"),
        _row(6, 120, encounter="unrelated"),
    ]
    _v3_id, v3_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v3.json")
    )
    _v4_id, v4_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v4.json")
    )

    assert retention_evidence_encounters(rows, rules=v3_rules) == set()
    assert retention_evidence_encounters(rows, rules=v4_rules) == set()


def test_truth_does_not_select_routing_inputs_or_targets() -> None:
    rows = [
        _row(1, 0, encounter="first"),
        _row(2, 0, encounter="first"),
        _row(3, 90, encounter="unreviewed"),
        _row(4, 90, encounter="unreviewed"),
    ]
    without_truth = replay_staged_half_enrollment(
        [rows],
        {},
        rules=RULES,
    )
    with_truth = replay_staged_half_enrollment(
        [rows],
        {},
        rules=RULES,
        truths=[{"S0001": "P100", "S0002": "P100"}],
    )

    assert _routing(with_truth) == _routing(without_truth)
    assert with_truth["routing_input_captures"] == 4
    assert with_truth["reviewed_person_captures"] == 2
    assert with_truth["half_profiles"] == 2
    assert with_truth["half_profiles_without_reviewed_person"] == 1
    assert with_truth["truth_used_for_routing"] is False


def test_aggregate_replay_reports_evidence_depth_without_ids_or_labels(
    tmp_path, monkeypatch, capsys
) -> None:
    output = tmp_path / "counts.json"
    rows = [
        _row(1, 0, encounter="sensitive-root"),
        _row(2, 0, encounter="sensitive-root"),
        _row(3, 90, encounter="sensitive-single"),
        _row(4, 90, encounter="sensitive-weak", norm=19),
    ]
    for row in rows[:3]:
        row["camera_role"] = "outside"
    rows[3]["camera_role"] = "sensitive-camera"
    monkeypatch.setattr(staged_half_eval, "load_gallery_rows", lambda path: rows)
    monkeypatch.setattr(staged_half_eval, "load_full_registry_references", lambda *a, **kw: {})
    monkeypatch.setattr(staged_half_eval, "load_person_truth", lambda path: {"S0001": "private-person"})
    monkeypatch.setattr(sys, "argv", [
        "replay", "--gallery", "gallery", "--registry", "registry", "--truth", "truth",
        "--aggregate-only", "--output", str(output),
    ])
    staged_half_eval.main()
    counts = json.loads(capsys.readouterr().out)
    assert counts == json.loads(output.read_text(encoding="utf8"))
    for marker in ("sensitive-", "S0001", "private-person", "half:0001"):
        assert marker not in json.dumps(counts)
    assert counts["reviewed_person_captures"] == 1
    assert counts["saved_evidence"] == {
        "tracker_epochs": 3, "single_crop_epochs": 2, "identity_grade_crops": 3,
        "by_camera_role": {
            "outside": {"epochs": 2, "below_two_identity_crops": 1, "unresolved_below_two": 1},
            "unknown": {"epochs": 1, "below_two_identity_crops": 1, "unresolved_below_two": 1},
        },
        "epochs_below_two_identity_crops": 2, "single_epoch_profiles": 1,
        "profile_states": {"provisional": 1},
        "actions": {"create_provisional": 1, "unresolved": 2},
        "unresolved_reasons": {"insufficient_creation_evidence": 1, "no_identity_grade_capture": 1},
    }


def test_read_only_replay_does_not_create_a_missing_gallery(tmp_path) -> None:
    missing = tmp_path / "absent.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        staged_half_eval.load_gallery_rows(missing)
    assert not missing.exists()


@pytest.mark.parametrize(
    "body",
    ["[56,57,150,300]", "null", None, "[", "{}", "1234", "[0,0,Infinity,300]", "[false,0,150,300]"],
)
def test_unverified_association_cannot_lock_or_reseed_a_profile(body) -> None:
    _, v7 = rules_from_candidate(DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v7.json"))
    root = [_row(i, 0, encounter="root") for i in range(1, 4)]
    wrong = {**_row(4, 0, encounter="return"), "track_bbox_json": body}
    if body is None:
        del wrong["track_bbox_json"]
    assert replay_staged_half_enrollment([root + [wrong]], {}, rules=RULES)["locked_half_profiles"] == 1
    for other in ([], [_row(i, 100, encounter="return") for i in (5, 6)]):
        result = replay_staged_half_enrollment([root + [wrong] + other], {}, rules=v7)
        assert _routing(result)[-1] == ("return", None, "unverified_face_association")
        assert result["half_profiles"] == 1 and result["locked_half_profiles"] == 0
        assert result["half_profile_states"][0]["encounter_ids"] == ["root"]
    result = replay_staged_half_enrollment([[wrong]], {"known": [np.array([1., 0.])]}, rules=v7)
    assert _routing(result) == [("return", None, "unverified_face_association")]


@pytest.mark.parametrize("candidate", ["staged_half_candidate_v6.json", "staged_half_candidate_v7.json"])
def test_conflicting_view_can_defer_creation_but_never_assign_an_identity(candidate) -> None:
    _, v5 = rules_from_candidate(DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v5.json"))
    _, guard = rules_from_candidate(DEFAULT_CANDIDATE_PATH.with_name(candidate))
    roots = [_row(i, 0, encounter="root") for i in (1, 2)]
    # Two consistent views look novel. The third passes acquisition but
    # fails consistency with the first seed, and resembles an existing root.
    suspect = [
        _row(3, 80, encounter="suspect"),
        _row(4, 79, encounter="suspect"),
        _row(5, 21, encounter="suspect"),
    ]
    clean = [_row(i, 0, encounter="clean") for i in (6, 7, 8)]
    rows = roots + suspect + clean
    baseline = replay_staged_half_enrollment([rows], {}, rules=v5)
    guarded = replay_staged_half_enrollment([rows], {}, rules=guard)
    assert baseline["half_profiles"] == 2
    assert guarded["half_profiles"] == 1
    assert _routing(guarded) == [
        ("root", "half:0001", "consistent_novel_capture_bundle"),
        ("suspect", None, "conflicting_novelty_evidence"),
        ("clean", "half:0001", "strict_return_supplies_mature_reference"),
    ]
    assert guarded["trace"][1]["strong"] == 2
    # No half identity exists in this replay. A full reference should block
    # novelty on the exact same evidence, not turn it into a full admission.
    full = {"known": [np.array([1.0, 0.0], dtype=np.float32)]}
    assert _routing(replay_staged_half_enrollment([suspect], full, rules=guard)) == [
        ("suspect", None, "conflicting_novelty_evidence"),
    ]


def test_novelty_guard_ignores_weak_or_unrelated_views_and_never_overrides_a_match() -> None:
    _, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v6.json"))
    roots = [_row(i, 0, encounter="root") for i in (1, 2)]
    new = [_row(i, 80, encounter="new") for i in (3, 4)]
    for extra in (_row(5, 21, encounter="new", norm=19), _row(5, 139, encounter="new")):
        result = replay_staged_half_enrollment([roots + new + [extra]], {}, rules=rules)
        assert result["trace"][-1]["action"] == "create_provisional"
    known = [_row(i, 0, encounter="return") for i in (5, 6)]
    known.append(_row(7, 60, encounter="return"))
    result = replay_staged_half_enrollment([roots + new + known], {}, rules=rules)
    assert _routing(result)[-1] == ("return", "half:0001", "clear_half_match")


def test_competing_full_identities_stay_unresolved() -> None:
    rows = [
        _row(1, 0, encounter="visit"),
        _row(2, 0, encounter="visit"),
    ]
    result = replay_staged_half_enrollment(
        [rows],
        {
            "A": [np.array([1.0, 0.0], dtype=np.float32)],
            "B": [np.array([1.0, 0.0], dtype=np.float32)],
        },
        rules=RULES,
    )

    assert _routing(result) == [("visit", None, "full_identity_gray_zone")]
    assert result["half_profiles"] == 0


def test_later_encounters_do_not_rewrite_earlier_routing() -> None:
    first = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
    ]
    future = first + [
        _row(3, 90, encounter="visit-2"),
        _row(4, 90, encounter="visit-2"),
    ]
    before = replay_staged_half_enrollment([first], {}, rules=RULES)
    after = replay_staged_half_enrollment([future], {}, rules=RULES)

    assert _routing(after)[: len(before["trace"])] == _routing(before)


def test_strict_three_crop_return_can_lock_two_crop_provisional_profile() -> None:
    rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 0, encounter="visit-2"),
        _row(4, 0, encounter="visit-2"),
        _row(5, 0, encounter="visit-2"),
    ]
    truth = {row["capture_id"]: "P100" for row in rows}
    result = replay_staged_half_enrollment(
        [rows],
        {},
        rules=RULES,
        truths=[truth],
    )

    assert result["half_profiles"] == 1
    assert result["locked_half_profiles"] == 1
    assert result["metrics"] == {
        "established_people": 1,
        "return_events": 1,
        "correct_returns": 1,
    }
    assert result["trace"][1]["action"] == "lock_half"
    assert result["half_profile_states"] == [
        {
            "profile_id": "half:0001",
            "state": "locked",
            "encounter_ids": ["visit-1", "visit-2"],
            "reference_capture_ids": ["S0003", "S0004", "S0005"],
            "reviewed_truth": ["P100"],
        }
    ]


def test_locked_profile_returns_to_strict_match_threshold() -> None:
    rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 0, encounter="visit-1"),
        _row(4, 55, encounter="visit-2"),
        _row(5, 55, encounter="visit-3"),
    ]
    result = replay_staged_half_enrollment([rows], {}, rules=RULES)

    assert result["trace"][1]["action"] == "lock_half"
    assert result["trace"][2]["target"] is None
    assert result["trace"][2]["reason"] == "half_identity_gray_zone"


def test_v3_locked_consensus_rescue_requires_multiple_moderate_crops() -> None:
    rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 0, encounter="visit-1"),
        _row(4, 55, encounter="visit-2"),
        _row(5, 53, encounter="visit-3"),
        _row(6, 56, encounter="visit-3"),
    ]
    _v2_id, v2_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v2.json")
    )
    v3_id, v3_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v3.json")
    )

    v2 = replay_staged_half_enrollment([rows], {}, rules=v2_rules)
    v3 = replay_staged_half_enrollment([rows], {}, rules=v3_rules)

    assert v2["trace"][2]["target"] is None
    assert v2["trace"][2]["reason"] == "half_identity_gray_zone"
    assert v3_id == "adaface-staged-provisional-v3"
    assert v3_rules.locked_consensus_min_strong == 2
    assert v3_rules.locked_consensus_peak == 0.60
    assert v3_rules.locked_consensus_per_crop == 0.54
    assert v3["trace"][2]["target"] == "half:0001"
    assert v3["trace"][2]["action"] == "match_locked"
    assert v3["trace"][2]["reason"] == "locked_multi_crop_consensus"


def test_v3_locked_consensus_rescue_rejects_single_crop_and_provisional_profile() -> None:
    _candidate_id, v3_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v3.json")
    )

    single_crop_rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 0, encounter="visit-1"),
        _row(4, 55, encounter="visit-2"),
        _row(5, 53, encounter="visit-3"),
    ]
    single_crop = replay_staged_half_enrollment(
        [single_crop_rows],
        {},
        rules=v3_rules,
    )

    assert single_crop["trace"][2]["target"] is None
    assert single_crop["trace"][2]["reason"] == "half_identity_gray_zone"

    provisional_rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 53, encounter="visit-2"),
        _row(4, 56, encounter="visit-2"),
    ]
    provisional = replay_staged_half_enrollment(
        [provisional_rows],
        {},
        rules=v3_rules,
    )

    assert provisional["trace"][1]["target"] is None
    assert provisional["trace"][1]["reason"] == "half_identity_gray_zone"


def test_v4_provisional_consensus_reuses_without_locking_or_updating_refs() -> None:
    rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 52, encounter="visit-2"),
        _row(4, 54, encounter="visit-2"),
    ]
    _v3_id, v3_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v3.json")
    )
    v4_id, v4_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v4.json")
    )

    v3 = replay_staged_half_enrollment([rows], {}, rules=v3_rules)
    v4 = replay_staged_half_enrollment([rows], {}, rules=v4_rules)

    assert v3["trace"][1]["target"] is None
    assert v3["trace"][1]["reason"] == "half_identity_gray_zone"
    assert v4_id == "adaface-staged-provisional-v4"
    assert v4_rules.provisional_consensus_min_strong == 2
    assert v4_rules.provisional_consensus_peak == 0.60
    assert v4_rules.provisional_consensus_per_crop == 0.58
    assert v4["trace"][1]["target"] == "half:0001"
    assert v4["trace"][1]["action"] == "match_provisional"
    assert v4["trace"][1]["reason"] == "provisional_multi_crop_consensus"
    assert v4["half_profile_states"] == [
        {
            "profile_id": "half:0001",
            "state": "provisional",
            "encounter_ids": ["visit-1", "visit-2"],
            "reference_capture_ids": ["S0001", "S0002"],
            "reviewed_truth": [],
        }
    ]


def test_v4_provisional_consensus_preserves_full_gray_zone() -> None:
    rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 52, encounter="visit-2"),
        _row(4, 54, encounter="visit-2"),
    ]
    _candidate_id, v4_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v4.json")
    )
    full_reference = np.array(
        [
            math.cos(math.radians(125)),
            math.sin(math.radians(125)),
        ],
        dtype=np.float32,
    )

    result = replay_staged_half_enrollment(
        [rows],
        {"registry:0000": [full_reference]},
        rules=v4_rules,
    )

    assert result["trace"][1]["target"] is None
    assert result["trace"][1]["reason"] == "full_identity_gray_zone"


def test_v3_locked_consensus_rescue_preserves_full_identity_gray_zone() -> None:
    rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 0, encounter="visit-1"),
        _row(4, 55, encounter="visit-2"),
        _row(5, 53, encounter="visit-3"),
        _row(6, 56, encounter="visit-3"),
    ]
    _candidate_id, v3_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v3.json")
    )
    full_reference = np.array(
        [
            math.cos(math.radians(125)),
            math.sin(math.radians(125)),
        ],
        dtype=np.float32,
    )

    result = replay_staged_half_enrollment(
        [rows],
        {"registry:0000": [full_reference]},
        rules=v3_rules,
    )

    assert result["trace"][2]["target"] is None
    assert result["trace"][2]["reason"] == "full_identity_gray_zone"


def test_v3_locked_consensus_rescue_requires_peak_and_per_crop_floor() -> None:
    _candidate_id, v3_rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v3.json")
    )

    below_peak_rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 0, encounter="visit-1"),
        _row(4, 55, encounter="visit-2"),
        _row(5, 55, encounter="visit-3"),
        _row(6, 56, encounter="visit-3"),
    ]
    below_peak = replay_staged_half_enrollment(
        [below_peak_rows],
        {},
        rules=v3_rules,
    )
    assert below_peak["trace"][2]["target"] is None
    assert below_peak["trace"][2]["reason"] == "half_identity_gray_zone"

    below_floor_rows = [
        _row(1, 0, encounter="visit-1"),
        _row(2, 0, encounter="visit-1"),
        _row(3, 0, encounter="visit-1"),
        _row(4, 55, encounter="visit-2"),
        _row(5, 53, encounter="visit-3"),
        _row(6, 59, encounter="visit-3"),
    ]
    below_floor = replay_staged_half_enrollment(
        [below_floor_rows],
        {},
        rules=v3_rules,
    )
    assert below_floor["trace"][2]["target"] is None
    assert below_floor["trace"][2]["reason"] == "half_identity_gray_zone"


def test_wrong_first_admission_is_a_purity_failure_not_establishment() -> None:
    rows = [
        _row(1, 0, encounter="wrong-full"),
        _row(2, 0, encounter="wrong-full"),
    ]
    truth = {row["capture_id"]: "P200" for row in rows}
    result = replay_staged_half_enrollment(
        [rows],
        {"P100": [np.array([1.0, 0.0], dtype=np.float32)]},
        rules=RULES,
        truths=[truth],
        full_truth_labels={"P100": "P100"},
    )

    assert result["trace"][0]["target"] == "full:P100"
    assert result["metrics"] == {"wrong_person_admissions": 1}
    assert result["dataset_metrics"] == {
        "0": {"wrong_person_admissions": 1}
    }


def test_rejected_mixed_track_crop_does_not_contaminate_profile_truth() -> None:
    rows = [
        _row(1, 0, encounter="clean"),
        _row(2, 0, encounter="clean"),
        _row(3, 0, encounter="mixed-track"),
        _row(4, 90, encounter="mixed-track"),
    ]
    truth = {
        "S0001": "P100",
        "S0002": "P100",
        "S0003": "P100",
        "S0004": "P200",
    }
    result = replay_staged_half_enrollment(
        [rows],
        {},
        rules=RULES,
        truths=[truth],
    )

    assert result["mixed_reviewed_encounters"] == 1
    assert result["mixed_half_profiles"] == {}
    assert result["trace"][1]["truth"] == ["P100", "P200"]
    assert result["trace"][1]["identity_evidence_truth"] == ["P100"]


def test_registry_routing_loads_all_enabled_identities_without_binding(tmp_path) -> None:
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "stores": [
                    {
                        "embedding_backend": "test",
                        "identities": [
                            {
                                "label": "Hidden Name A",
                                "enabled": True,
                                "embeddings": [[1.0, 0.0], [1.0, 0.0]],
                                "samples": [
                                    {"is_template": True},
                                    {"is_template": True},
                                ],
                            },
                            {
                                "label": "Hidden Name B",
                                "enabled": True,
                                "embeddings": [[0.0, 1.0], [0.0, 1.0]],
                                "samples": [
                                    {"is_template": True},
                                    {"is_template": True},
                                ],
                            },
                            {
                                "label": "Disabled",
                                "enabled": False,
                                "embeddings": [[-1.0, 0.0]],
                                "samples": [{}],
                            },
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    references = load_full_registry_references(
        registry,
        backend_id="test",
        embedding_dim=2,
    )
    assert set(references) == {"registry:0000", "registry:0001"}
    assert all("Hidden Name" not in route_id for route_id in references)


def test_unbound_full_identity_still_competes_in_routing() -> None:
    rows = [
        _row(1, 90, encounter="visit"),
        _row(2, 90, encounter="visit"),
    ]
    result = replay_staged_half_enrollment(
        [rows],
        {
            "registry:0000": [np.array([1.0, 0.0], dtype=np.float32)],
            "registry:0001": [np.array([0.0, 1.0], dtype=np.float32)],
        },
        rules=RULES,
        truths=[{"S0001": "P200", "S0002": "P200"}],
        full_truth_labels={"registry:0000": "P100"},
    )

    assert result["trace"][0]["target"] == "full:registry:0001"
    assert result["full_profiles_loaded"] == 2
    assert result["full_profiles_with_truth_binding"] == 1
    assert result["metrics"] == {"unscored_full_admissions": 1}


def test_full_truth_binding_does_not_change_routing() -> None:
    rows = [
        _row(1, 90, encounter="visit"),
        _row(2, 90, encounter="visit"),
    ]
    references = {
        "registry:0000": [np.array([1.0, 0.0], dtype=np.float32)],
        "registry:0001": [np.array([0.0, 1.0], dtype=np.float32)],
    }
    without_binding = replay_staged_half_enrollment(
        [rows],
        references,
        rules=RULES,
    )
    with_binding = replay_staged_half_enrollment(
        [rows],
        references,
        rules=RULES,
        full_truth_labels={"registry:0000": "P100"},
    )

    assert _routing(with_binding) == _routing(without_binding)


def test_tracked_default_candidate_matches_frozen_rule_contract() -> None:
    candidate_id, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    assert candidate_id == "adaface-staged-provisional-v5"
    assert rules.full_match == RULES.full_match
    assert rules.provisional_match == RULES.provisional_match
    assert rules.mature_match == RULES.mature_match
    assert rules.locked_match == RULES.locked_match
    assert rules.margin == RULES.margin
    assert rules.locked_consensus_min_strong == 2
    assert rules.locked_consensus_peak == 0.60
    assert rules.locked_consensus_per_crop == 0.54
    assert rules.provisional_consensus_min_strong == 2
    assert rules.provisional_consensus_peak == 0.60
    assert rules.provisional_consensus_per_crop == 0.58
    assert rules.full_consensus_min_strong == 2
    assert rules.full_consensus_peak == 0.60
    assert rules.full_consensus_per_crop == 0.54
    assert rules.preserve_founding_on_lock is True
    assert rules.locked_view_root_anchor_floor == 0.54
    assert rules.locked_view_score_improvement == 0.05


def test_v4_candidate_keeps_v5_reference_enrichment_disabled() -> None:
    candidate_id, rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v4.json")
    )

    assert candidate_id == "adaface-staged-provisional-v4"
    assert rules.preserve_founding_on_lock is False
    assert rules.locked_view_root_anchor_floor is None
    assert rules.full_consensus_min_strong == 0


def test_v3_candidate_keeps_provisional_consensus_rescue_disabled() -> None:
    candidate_id, rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v3.json")
    )

    assert candidate_id == "adaface-staged-provisional-v3"
    assert rules.provisional_consensus_min_strong == 0
    assert rules.provisional_consensus_peak is None
    assert rules.provisional_consensus_per_crop is None


def test_v2_candidate_keeps_locked_consensus_rescue_disabled() -> None:
    candidate_id, rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v2.json")
    )

    assert candidate_id == "adaface-staged-provisional-v2"
    assert rules == RULES


def test_legacy_candidate_without_locked_threshold_replays_old_behavior() -> None:
    candidate_id, rules = rules_from_candidate(
        DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v1.json")
    )

    assert candidate_id == "adaface-staged-provisional-v1"
    assert rules.locked_match == rules.mature_match == 0.40


def test_v5_preserves_founding_references_on_lock_preventing_duplicate_profile() -> None:
    _cid, v5_rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    # E1 creates provisional at 0 deg; E2 locks at 45 deg (cos(45)=0.707 >= 0.64);
    # E3 returns at -20 deg: cos(-20 - 0)=0.940 vs founding, cos(-20 - 45)=0.423 vs E2 alone.
    rows = [
        _row(1, 0.0, encounter="E1", view="center"),
        _row(2, 0.0, encounter="E1", view="center"),
        _row(3, 45.0, encounter="E2", view="center"),
        _row(4, 45.0, encounter="E2", view="center"),
        _row(5, 45.0, encounter="E2", view="center"),
        _row(6, -20.0, encounter="E3", view="left"),
        _row(7, -20.0, encounter="E3", view="left"),
    ]
    result = replay_staged_half_enrollment([rows], {}, rules=v5_rules)
    assert result["half_profiles"] == 1
    assert [t["action"] for t in result["trace"]] == [
        "create_provisional",
        "lock_half",
        "match_locked",
    ]
    assert result["trace"][2]["target"] == "half:0001"


def test_v5_locked_view_enrichment_improves_cross_view_return_without_drift() -> None:
    _cid, v5_rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    # E1 creates mature at 0 deg (center); E2 locks with a center crop at 0 deg and
    # a left crop at 50 deg (cos(50)=0.643 >= 0.54 anchor); E3 returns with a single
    # left crop at 70 deg (cos(70)=0.342 vs root, cos(20)=0.940 vs enriched left ref).
    rows = [
        _row(1, 0.0, encounter="E1", view="center"),
        _row(2, 0.0, encounter="E1", view="center"),
        _row(3, 0.0, encounter="E1", view="center"),
        _row(4, 0.0, encounter="E2", view="center"),
        _row(5, 50.0, encounter="E2", view="left"),
        _row(6, 70.0, encounter="E3", view="left"),
    ]
    result = replay_staged_half_enrollment([rows], {}, rules=v5_rules)
    assert result["half_profiles"] == 1
    assert result["trace"][2]["action"] == "match_locked"
    assert result["trace"][2]["target"] == "half:0001"
    # Verify an unanchored angle (cos(70)=0.342 < 0.54) from E3 did NOT replace the left ref.
    ref_ids = result["half_profile_states"][0]["reference_capture_ids"]
    assert "S0005" in ref_ids
    assert "S0006" not in ref_ids


@pytest.mark.parametrize("face", ["[", "[0,0]", "[1,2,3,null]", "[0,0,112,Infinity]", None])
def test_invalid_face_bounds_do_not_abort_other_encounters(face) -> None:
    _, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH.with_name("staged_half_candidate_v7.json"))
    damaged = _row(1, 0, encounter="bad")
    if face is None:
        del damaged["face_bbox_json"]
    else:
        damaged["face_bbox_json"] = face
    rows = [damaged, _row(2, 0, encounter="valid"), _row(3, 0, encounter="valid")]
    result = replay_staged_half_enrollment([rows], {}, rules=rules)
    assert _routing(result)[0] == ("bad", None, "unverified_face_association")
    assert result["trace"][1]["action"] == "create_provisional"


def test_replaced_view_remains_replay_evidence_not_an_active_reference(tmp_path) -> None:
    from pipeline.recognition.candidate_gallery import _derive_lifecycle_state

    registry = tmp_path / "registry.json"
    registry.write_text('{"stores":[]}', encoding="utf-8")
    rows = [_row(i, 0, encounter="root") for i in (1, 2, 3)] + [
        _row(4, 0, encounter="lock"),
        _row(5, 45, encounter="early", view="left"),
        _row(6, 80, encounter="return", view="left"),
        _row(7, 0, encounter="upgrade", view="left"),
    ]
    improved = json.loads(rows[-1]["quality_json"])
    improved["aligned_laplacian_var"] = 1000
    rows[-1]["quality_json"] = json.dumps(improved)
    lifecycle, protected = _derive_lifecycle_state(rows, registry)
    profile = lifecycle["half_profile_states"][0]
    assert "S0007" in profile["reference_capture_ids"]
    assert "S0005" not in profile["reference_capture_ids"]
    assert "return" in profile["encounter_ids"]
    # Only the superseded 45-degree view explained the 80-degree return.
    # Keep that update, not every match made with it.
    assert protected == {"root", "lock", "early", "upgrade"}
    without_early, _ = _derive_lifecycle_state(rows[:4] + rows[5:], registry)
    assert "return" not in without_early["half_profile_states"][0]["encounter_ids"]


def test_v5_full_consensus_rescue_reuses_enrolled_identity() -> None:
    _cid, v5_rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    full_refs = {"registry:0000": [np.array([1.0, 0.0], dtype=np.float32)]}
    # Two strong crops at 52 deg (cos=0.616 >= 0.60 peak) and 55 deg (cos=0.574 >= 0.54 per-crop)
    rows = [
        _row(1, 52.0, encounter="E1", view="center"),
        _row(2, 55.0, encounter="E1", view="center"),
    ]
    result = replay_staged_half_enrollment([rows], full_refs, rules=v5_rules)
    assert result["half_profiles"] == 0
    assert result["trace"][0]["action"] == "match_full"
    assert result["trace"][0]["reason"] == "full_multi_crop_consensus"
    assert result["trace"][0]["target"] == "full:registry:0000"
