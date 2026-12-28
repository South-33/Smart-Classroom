from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from pipeline.recognition.candidate_profiles import (
    build_candidate_profiles,
    capture_view,
    sample_quality,
    select_capture_ids,
    CAPTURE_CONTRACT,
)
from pipeline.recognition.candidate_gallery import replay_review_topology


def _rows(encounter: str, angles: list[float], *, visit: int, slot: str = "A") -> list[dict]:
    rows = []
    for index, angle in enumerate(angles):
        radians = math.radians(angle)
        capture_id = f"{encounter}-{index}"
        rows.append({
            "capture_id": capture_id,
            "encounter_id": encounter,
            "created_at": visit * 10 + index,
            "timestamp_ms": visit * 10000 + index * 1000,
            "run_id": "run",
            "slot_id": slot,
            "backend_id": "test-rgb",
            "embedding_dim": 2,
            "embedding": np.array([math.cos(radians), math.sin(radians)], dtype="<f4").tobytes(),
            "face_sha256": hashlib.sha256(capture_id.encode()).hexdigest(),
            "quality_json": json.dumps({"aligned_laplacian_var": 80, "aligned_mean_luma": 110,
                "aligned_black_clip_ratio": 0, "aligned_white_clip_ratio": 0,
                "aligned_min_half_luma": 110, "aligned_max_half_luma": 110,
                "aligned_chroma_noise_ratio": 0,
                "inter_eye_distance_px": 45, "capture_view": "center", "capture_contract": CAPTURE_CONTRACT}),
            "face_bbox_json": "[0,0,112,112]",
        })
    return rows


def _profiles(rows: list[dict]) -> list[dict]:
    return build_candidate_profiles(rows, replay_review_topology({row["encounter_id"] for row in rows}, []))


def test_one_lucky_embedding_does_not_join_profiles() -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("b", [0, 100], visit=2)
    assert len(_profiles(rows)) == 2


@pytest.mark.parametrize("rival_visit", [2, 4])
@pytest.mark.parametrize("query_angles", [[0, 45], [45, 0]])
def test_group_minimum_cannot_hide_a_source_that_favors_another_root(rival_visit, query_angles) -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("b", [60, 61], visit=rival_visit)
    rows += _rows("query", query_angles, visit=3)
    assert sorted(sorted(profile["encounter_ids"]) for profile in _profiles(rows)) == [["a"], ["b"], ["query"]]


def test_added_visits_cannot_extend_the_fixed_identity_reference() -> None:
    rows = _rows("a", [0, 1], visit=1)
    rows += _rows("b", [49, 50], visit=2)
    assert sorted(sorted(profile["encounter_ids"]) for profile in _profiles(rows)) == [["a", "b"]]
    rows += _rows("c", [99, 100], visit=3)
    profiles = _profiles(rows)
    assert sorted(sorted(profile["encounter_ids"]) for profile in profiles) == [["a"], ["b"], ["c"]]


def test_physical_conflict_cannot_hide_an_ambiguous_identity_competitor() -> None:
    roots = _rows("a", [0, 1], visit=1) + _rows("b", [100, 101], visit=2)
    query = _rows("query", [50, 51], visit=3)
    assert sorted(sorted(profile["encounter_ids"]) for profile in _profiles(roots + query)) == [["a"], ["b"], ["query"]]
    wrong_member = _rows("wrong", [0, 1], visit=3)
    rows = roots + wrong_member + query
    for index, row in enumerate(rows):
        row["capture_sequence"] = index
    profiles = _profiles(rows)
    assert sorted(sorted(profile["encounter_ids"]) for profile in profiles) == [["a", "wrong"], ["b"], ["query"]]


def test_later_competitor_reopens_an_earlier_provisional_join() -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("query", [45, 46], visit=2)
    assert len(_profiles(rows)) == 1
    rows += _rows("b", [90, 91], visit=3)
    profiles = _profiles(rows)
    assert sorted(sorted(profile["encounter_ids"]) for profile in profiles) == [["a"], ["b"], ["query"]]


@pytest.mark.parametrize(("angles", "visit", "reason"), [
    ([0], 2, "insufficient_distinct_sources"),
    ([100, 101], 2, "similarity_floor"),
    ([0, 1], 1, "same_camera_overlap"),
    ([0, 1], 2, "matched"),
])
def test_grouping_diagnostics_explain_checks_without_changing_profiles(angles, visit, reason) -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("query", angles, visit=visit)
    topology = replay_review_topology({row["encounter_id"] for row in rows}, [])
    decisions = []
    expected = build_candidate_profiles(rows, topology)
    actual = build_candidate_profiles(rows, topology, decisions=decisions)
    assert actual == expected
    decision = next(item for item in decisions if item["encounter_ids"] == ["query"] and item["phase"] == "admission")
    assert decision["reason"] == reason
    assert decision["target_profile_id"] == ("candidate-a" if reason == "matched" else None)
    preferences = decision["source_preferences"]
    if reason == "insufficient_distinct_sources":
        assert preferences == []
    else:
        assert [item["capture_id"] for item in preferences] == [f"query-{i}" for i in range(len(angles))]
        assert all(item["roots"][0]["profile_id"] == "candidate-a" for item in preferences)
        assert all(item["roots"][0]["reference_capture_ids"] == ["a-0", "a-1"] for item in preferences)
        assert all(np.isfinite(item["roots"][0]["similarity"]) for item in preferences)


@pytest.mark.parametrize(("rival_angles", "reason"), [
    ([90, 91], "competing_roots"), ([60, 61], "different_root"),
])
def test_grouping_diagnostics_include_withdrawn_admissions(rival_angles, reason) -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("query", [45, 46], visit=2) + _rows("b", rival_angles, visit=3)
    topology = replay_review_topology({row["encounter_id"] for row in rows}, [])
    decisions = []
    assert build_candidate_profiles(rows, topology, decisions=decisions) == _profiles(rows)
    query = [item for item in decisions if item["encounter_ids"] == ["query"]]
    assert [(item["phase"], item["reason"]) for item in query] == [
        ("admission", "matched"), ("recheck", reason),
    ]
    for preference in query[-1]["source_preferences"]:
        assert {root["profile_id"] for root in preference["roots"]} == {"candidate-a", "candidate-b"}
        for root in preference["roots"]:
            encounter = root["profile_id"].removeprefix("candidate-")
            assert root["reference_capture_ids"] == [f"{encounter}-0", f"{encounter}-1"]


def test_grouping_diagnostics_preserve_source_and_review_exclusions() -> None:
    roots = _rows("a", [0, 1], visit=1)
    for change, reason in (("quality", "ineligible_source"), ("pixels", "insufficient_distinct_sources"),
                           ("backend", "no_compatible_root"), ("embedding", "incompatible_or_invalid_embeddings"),
                           ("review", "explicit_separation")):
        query = _rows("query", [0, 1], visit=2)
        topology = {"profiles": [{"a"}, {"query"}], "cannot_link_pairs": []}
        if change == "quality":
            query[0]["quality_json"] = "{}"
        elif change == "pixels":
            query[1]["face_sha256"] = query[0]["face_sha256"]
        elif change == "backend":
            for row in query:
                row["backend_id"] = "other"
        elif change == "embedding":
            query[0]["embedding"] = np.zeros(2, dtype="<f4").tobytes()
        else:
            topology["cannot_link_pairs"] = [["a", "query"]]
        decisions = []
        assert build_candidate_profiles(roots + query, topology, decisions=decisions) == build_candidate_profiles(roots + query, topology)
        assert next(item for item in decisions if item["encounter_ids"] == ["query"])["reason"] == reason


def test_ambiguous_competitors_remain_separate() -> None:
    rows = _rows("a", [0, 1], visit=1)
    rows += _rows("b", [100, 101], visit=2)
    rows += _rows("c", [50, 51], visit=3)
    assert len(_profiles(rows)) == 3


def test_mixed_seed_cannot_authorize_future_members() -> None:
    rows = _rows("a", [0, 100], visit=1) + _rows("b", [0, 1], visit=2)
    assert len(_profiles(rows)) == 2


def test_simultaneous_same_camera_tracks_stay_separate() -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("b", [0, 1], visit=1)
    assert len(_profiles(rows)) == 2


def test_separate_visits_do_not_form_a_continuous_presence_window() -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("b", [0, 1], visit=2) + _rows("c", [0, 1], visit=3)
    assert [sorted(profile["encounter_ids"]) for profile in _profiles(rows)] == [["a", "b", "c"]]


def test_one_source_face_cannot_authorize_a_cross_visit_group() -> None:
    rows = _rows("a", [0], visit=1) + _rows("b", [0, 1], visit=2)
    assert len(_profiles(rows)) == 2


def test_incompatible_backends_cannot_join() -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("b", [0, 1], visit=2)
    for row in rows[2:]:
        row["backend_id"] = "different-checkpoint"
    assert len(_profiles(rows)) == 2


def test_earlier_incomplete_crop_contract_cannot_seed_new_profiles() -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("b", [0, 1], visit=2)
    for row in rows[:2]:
        row["quality_json"] = "{}"
    profiles = _profiles(rows)
    assert len(profiles) == 2
    assert sum(profile["current_crop_contract"] for profile in profiles) == 1


def test_rejected_source_cannot_disable_grouping_of_usable_evidence() -> None:
    rows = _rows("a", [0, 1], visit=1) + _rows("b", [0, 1], visit=2)
    rejected = _rows("excluded", [0], visit=3)[0]
    metrics = json.loads(rejected["quality_json"])
    metrics["aligned_min_half_luma"] = 5
    rejected["quality_json"] = json.dumps(metrics)
    rejected["embedding"] = np.array([float("nan"), 0], dtype="<f4").tobytes()
    profiles = _profiles([*rows, rejected])
    assert sorted(sorted(profile["encounter_ids"]) for profile in profiles) == [["a", "b"], ["excluded"]]


def test_quality_ranks_native_detail_and_reports_darkness_separately() -> None:
    good = sample_quality({"aligned_laplacian_var": 100, "aligned_mean_luma": 135,
        "aligned_min_half_luma": 135, "aligned_max_half_luma": 135,
        "aligned_chroma_noise_ratio": 0,
        "aligned_black_clip_ratio": 0, "aligned_white_clip_ratio": 0, "inter_eye_distance_px": 45}, [0, 0, 112, 112])
    poor = sample_quality({"laplacian_var": 20, "mean_luma": 10, "black_clip_ratio": 0.4}, [0, 0, 40, 40])
    assert good["selection_score"] > poor["selection_score"]
    assert "Low light" in poor["defects"]
    assert "Small native face" in poor["defects"]
    assert good["eligible"] is True
    assert poor["eligible"] is False


def test_native_detail_uses_observed_eyes_instead_of_reconstructed_alignment() -> None:
    metrics = json.loads(_rows("a", [0], visit=1)[0]["quality_json"])
    metrics["source_face_landmarks"] = [[20, 40], [50, 40], [42, 60]]
    assert "Small native face" in sample_quality(metrics, [0, 0, 112, 112])["defects"]
    metrics["source_face_landmarks"][1][0] = 60
    metrics["inter_eye_distance_px"] = 20
    assert sample_quality(metrics, [0, 0, 112, 112])["eligible"]


def test_view_selection_keeps_distinct_pixels_before_filling_remaining_slots() -> None:
    rows = _rows("a", [0, 1, 2], visit=1)
    metrics = json.loads(rows[1]["quality_json"])
    metrics["capture_view"] = "left"
    rows[1]["quality_json"] = json.dumps(metrics)
    rows[1]["face_sha256"] = rows[0]["face_sha256"]
    assert select_capture_ids(rows, maximum=2) == [rows[0]["capture_id"], rows[2]["capture_id"]]


@pytest.mark.parametrize(("offset", "expected"), [(-20, "left"), (0, "center"), (20, "right")])
def test_view_uses_only_observed_eyes_and_nose(offset: int, expected: str) -> None:
    points = np.array([[0, 0], [100, 0], [50 + offset, 50], [-999, 999], [999, -999]], dtype=np.float32)
    assert capture_view(points) == expected


def test_capture_rank_switches_to_missing_side_view_after_center_is_covered() -> None:
    from types import SimpleNamespace
    from pipeline.recognition.candidate_profiles import capture_rank

    center = SimpleNamespace(
        confidence=0.95,
        source_landmarks=np.array([[20, 40], [60, 40], [40, 60]], dtype=np.float32),
    )
    left = SimpleNamespace(
        confidence=0.95,
        source_landmarks=np.array([[20, 40], [60, 40], [30, 60]], dtype=np.float32),
    )
    bbox = (0, 0, 100, 100)

    assert capture_rank(center, bbox, 0.5, needed_views=frozenset({"center", "left"})) > capture_rank(
        left, bbox, 0.9, needed_views=frozenset({"center", "left"})
    )
    assert capture_rank(left, bbox, 0.5, needed_views=frozenset({"left", "right"})) > capture_rank(
        center, bbox, 0.9, needed_views=frozenset({"left", "right"})
    )


def test_build_candidate_profiles_matches_with_prepared_cache() -> None:
    from pipeline.recognition.candidate_profiles import capture_quality
    from pipeline.recognition.half_lifecycle import unit_vector

    rows = [
        *_rows("enc-a", [0.0, 4.0], visit=1),
        *_rows("enc-b", [2.0, 6.0], visit=2),
        *_rows("enc-c", [88.0, 92.0], visit=3),
    ]
    topology = replay_review_topology({row["encounter_id"] for row in rows}, [])
    prepared = {
        str(row["capture_id"]): {
            "capture_id": str(row["capture_id"]),
            "source": (row["embedding"], row["quality_json"], row["face_bbox_json"]),
            "embedding": unit_vector(np.frombuffer(row["embedding"], dtype="<f4")),
            "quality": capture_quality(row),
        }
        for row in rows
    }
    assert build_candidate_profiles(rows, topology, prepared=prepared) == build_candidate_profiles(rows, topology)


def test_sample_quality_rejects_high_iso_color_noise() -> None:
    base = {
        "min_face_side_px": 120.0,
        "inter_eye_distance_px": 45.0,
        "aligned_laplacian_var": 80.0,
        "aligned_mean_luma": 130.0,
        "aligned_min_half_luma": 100.0,
        "aligned_max_half_luma": 150.0,
        "aligned_black_clip_ratio": 0.0,
        "aligned_white_clip_ratio": 0.0,
        "aligned_chroma_noise_ratio": 0.1,
        "edge_touch_ratio": 0.0,
        "capture_view": "center",
    }
    assert sample_quality(base, (0, 0, 120, 120), 0.95)["eligible"] is True

    normal_yuyv = dict(base, aligned_chroma_noise_ratio=1.2)
    assert sample_quality(normal_yuyv, (0, 0, 120, 120), 0.95)["eligible"] is True

    noisy = dict(base, aligned_chroma_noise_ratio=2.5)
    noisy_q = sample_quality(noisy, (0, 0, 120, 120), 0.95)
    assert noisy_q["eligible"] is False
    assert "Color noise" in noisy_q["defects"]
