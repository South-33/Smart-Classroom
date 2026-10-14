"""Offline gallery evidence checks; no runtime models, cameras or identity writes."""

from __future__ import annotations

import json
import gzip
from pathlib import Path

import numpy as np
import pytest

from pipeline.production.recognition.pilot_gallery_eval import (
    ranked_anchor_scores,
    review_candidates,
    reviewed_identity_candidates,
    known_visit_candidates,
    runtime_risk_diagnostics,
    registry_diagnostics,
    shadow_gallery_diagnostics,
    simulate_stable_gallery,
    reviewed_provisional_store_diagnostics,
    reviewed_visit_diagnostics,
)
from pipeline.production.recognition.provisional_gallery import (
    EncounterBuilder,
    GalleryPolicy,
    ShadowObservation,
    TrackEpoch,
)
from pipeline.production.recognition.provisional_review_store import ProvisionalReviewStore
from pipeline.production.recognition.shadow_gallery import ShadowFaceGalleryStore


def _write_visits(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _visit(person: str, encounter: str, split: str, vector: list[float], *,
           group: str | None = None, reviewed: bool = True,
           backend: str = "rgb-v1") -> dict:
    return {
        "person_id": person, "encounter_id": encounter,
        "capture_group_id": group or encounter, "split": split,
        "embedding": vector, "reviewed": reviewed, "backend": backend,
    }


def _reviewed_encounter(
    encounter_id: str,
    epoch_index: int,
    base: list[float],
):
    policy = GalleryPolicy(
        enrolled_hold_threshold=0.42,
        minimum_sample_median_similarity=0.4,
        trusted_anchor_budget=3,
        minimum_sample_gap_ms=0,
        duplicate_similarity=0.99999,
    )
    epoch = TrackEpoch(
        "review-run",
        "A",
        epoch_index,
        epoch_index,
        "adaface-test-rgb-v1",
    )
    builder = EncounterBuilder(policy, epoch)
    base_vector = np.asarray(base, dtype=np.float32)
    offsets = (
        ([0.0, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.12])
        if abs(float(base_vector[0])) >= abs(float(base_vector[1]))
        else ([0.0, 0.0, 0.0], [0.12, 0.0, 0.0], [0.0, 0.0, 0.12])
    )
    for index, offset in enumerate(offsets):
        vector = base_vector + np.asarray(offset, dtype=np.float32)
        assert builder.add(ShadowObservation(
            observation_id=f"{encounter_id}-{index}",
            epoch=epoch,
            embedding=vector,
            frame_index=100 + index,
            timestamp_ms=1_000.0 + index * 500.0,
            pad_status="live",
            official_status="unknown",
            official_best_score=0.1,
            association_ambiguous=False,
            quality_score=0.8,
            pose_bucket=("front", "left", "right")[index],
            face_side_px=100,
            embedding_norm=20.0,
        ))
    return builder.finalize(encounter_id=encounter_id)


def test_frozen_anchors_do_not_chain_through_a_bad_probe() -> None:
    a = np.array([[1.0, 0.0]], dtype=np.float32)
    b = np.array([[0.8, 0.6]], dtype=np.float32)
    c = np.array([[0.28, 0.96]], dtype=np.float32)
    # A resembles B, and B resembles C, but C does not match anchor A.
    assert float((a @ b.T)[0, 0]) > 0.75
    assert float((b @ c.T)[0, 0]) > 0.75
    original_anchor = a.copy()
    assert ranked_anchor_scores(c, {"A": a})[0][1] < 0.5
    assert ranked_anchor_scores(b, {"A": a})[0][1] > 0.75
    # A provisional matching proposal does not mutate the original reference.
    np.testing.assert_array_equal(a, original_anchor)
    assert ranked_anchor_scores(c, {"A": a})[0][1] < 0.5


def test_stable_gallery_association_cannot_chain_through_accepted_probe() -> None:
    # B is close enough to join A, and C is close to B. If B were promoted to
    # an anchor, single-link style growth would incorrectly pull C into A.
    report = simulate_stable_gallery(
        [
            ("A", np.array([[1.0, 0.0]], dtype=np.float32)),
            ("B", np.array([[0.8, 0.6]], dtype=np.float32)),
            ("C", np.array([[0.28, 0.96]], dtype=np.float32)),
        ],
        accept_threshold=0.75,
        review_threshold=0.5,
        margin=0.06,
    )
    assert [row["action"] for row in report["actions"]] == [
        "new_profile", "associate", "new_profile",
    ]
    assert report["actions"][1]["profile_id"] == "P1"
    assert report["actions"][2]["profile_id"] == "P2"
    assert report["profiles"] == [
        {"profile_id": "P1", "birth_encounter_id": "A", "anchor_count": 1},
        {"profile_id": "P2", "birth_encounter_id": "C", "anchor_count": 1},
    ]
    assert report["policy"]["later_observations_become_anchors"] is False
    assert report["policy"]["automatic_profile_merge"] is False


def test_stable_gallery_abstains_when_two_frozen_profiles_are_plausible() -> None:
    report = simulate_stable_gallery(
        [
            ("left", np.array([[1.0, 0.0]], dtype=np.float32)),
            ("right", np.array([[0.0, 1.0]], dtype=np.float32)),
            ("ambiguous", np.array([[1.0, 1.0]], dtype=np.float32)),
        ],
        accept_threshold=0.65,
        review_threshold=0.4,
        margin=0.1,
    )
    assert [row["action"] for row in report["actions"]] == [
        "new_profile", "new_profile", "abstain",
    ]
    ambiguous = report["actions"][2]
    assert ambiguous["profile_id"] is None
    assert ambiguous["best_score"] == pytest.approx(2 ** -0.5, abs=1e-6)
    assert ambiguous["runner_up_score"] == pytest.approx(2 ** -0.5, abs=1e-6)
    assert ambiguous["margin"] == pytest.approx(0.0)


def test_reviewed_provisional_store_reports_human_positive_and_negative_scores(tmp_path: Path) -> None:
    path = tmp_path / "review.sqlite3"
    store = ProvisionalReviewStore(path)
    first = _reviewed_encounter("private-a", 1, [1.0, 0.0, 0.0])
    repeat = _reviewed_encounter("private-b", 2, [0.99, 0.03, 0.0])
    different = _reviewed_encounter("private-c", 3, [0.0, 1.0, 0.0])
    for encounter in (first, repeat, different):
        store.save_encounter(encounter)
    store.append_action("link", "private-b", other_encounter_id="private-a")
    store.append_action("cannot_link", "private-a", other_encounter_id="private-c")

    report = reviewed_provisional_store_diagnostics(path)
    encoded = json.dumps(report)
    assert report["available"] is True
    assert report["saved_encounters"] == 3
    assert report["final_profiles"] == 2
    assert report["multi_encounter_profiles"] == 1
    assert report["positive_pairs"] == 1
    assert report["negative_pairs"] == 1
    assert report["positive_score"]["min"] > 0.95
    assert report["negative_score"]["max"] < 0.15
    assert report["observed_min_positive_minus_max_negative"] > 0.8
    assert report["observed_score_overlap"] is False
    assert report["automatic_threshold_validated"] is False
    assert report["action_replay"] == {
        "actions": 2,
        "applied": 2,
        "noop": 0,
        "stale": 0,
        "invalid": 0,
    }
    assert "private-a" not in encoded
    assert "private-b" not in encoded
    assert "private-c" not in encoded
    assert '"anchors"' not in encoded


def test_reviewed_provisional_store_drops_deleted_pair_from_truth(tmp_path: Path) -> None:
    path = tmp_path / "review.sqlite3"
    store = ProvisionalReviewStore(path)
    first = _reviewed_encounter("e1", 1, [1.0, 0.0, 0.0])
    different = _reviewed_encounter("e2", 2, [0.0, 1.0, 0.0])
    store.save_encounter(first)
    store.save_encounter(different)
    store.append_action("cannot_link", "e1", other_encounter_id="e2")
    assert store.delete_saved_encounter("e2")

    report = reviewed_provisional_store_diagnostics(path)
    assert report["saved_encounters"] == 1
    assert report["negative_pairs"] == 0
    assert report["negative_score"]["n"] == 0
    assert report["action_replay"]["stale"] == 1


def test_reviewed_cross_visit_counts_known_and_nonmember_once_per_visit(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    rows = [
        _visit("p1", "r1", "reference", [1, 0, 0], group="day1"),
        _visit("p2", "r2", "reference", [0, 1, 0], group="day1"),
        _visit("p1", "v1", "probe", [0.95, 0.05, 0], group="day2"),
        _visit("p1", "v1", "probe", [0.96, 0.04, 0], group="day2"),
        _visit("p3", "v2", "probe", [0, 0, 1], group="day3"),
    ]
    _write_visits(source, rows)
    report = reviewed_visit_diagnostics(source, thresholds=(0.5,), margins=(0.06,))
    assert report["reference_identities"] == 2
    assert report["held_out_probe_encounters"] == 2
    assert report["held_out_known_encounters"] == 1
    assert report["held_out_nonmember_encounters"] == 1
    assert report["experimental_operating_points"] == [{
        "threshold": 0.5, "margin": 0.06,
        "known_correct": 1, "known_wrong_identity": 0, "known_abstained": 0,
        "unknown_false_identified": 0, "unknown_rejected": 1,
    }]


def test_reviewed_visit_refuses_automatic_labels_and_session_leakage(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    rows = [
        _visit("p1", "r1", "reference", [1, 0], group="same"),
        _visit("p1", "v1", "probe", [1, 0], group="same"),
    ]
    _write_visits(source, rows)
    with pytest.raises(ValueError, match="leakage"):
        reviewed_visit_diagnostics(source)
    rows[1]["capture_group_id"] = "another"
    rows[1]["reviewed"] = False
    _write_visits(source, rows)
    with pytest.raises(ValueError, match="review"):
        reviewed_visit_diagnostics(source)


def test_reviewed_visit_rejects_backend_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    rows = [
        _visit("p1", "r1", "reference", [1, 0]),
        _visit("p1", "v1", "probe", [1, 0], backend="legacy"),
    ]
    _write_visits(source, rows)
    with pytest.raises(ValueError, match="namespaces"):
        reviewed_visit_diagnostics(source)


def test_nonmember_near_one_anchor_is_counted_as_false_identification(tmp_path: Path) -> None:
    source = tmp_path / "reviewed.jsonl"
    _write_visits(source, [
        _visit("p1", "r1", "reference", [1, 0, 0], group="reference_day"),
        _visit("p2", "r2", "reference", [0, 1, 0], group="reference_day"),
        _visit("p3", "v1", "probe", [0.99, 0.1, 0], group="other_day"),
    ])
    report = reviewed_visit_diagnostics(source, thresholds=(0.5,), margins=(0.06,))
    assert report["experimental_operating_points"][0]["unknown_false_identified"] == 1
    assert report["experimental_operating_points"][0]["unknown_rejected"] == 0


def test_registry_reports_anonymous_in_sample_results(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"stores": [{
        "embedding_backend": "test-rgb-v1",
        "identities": [
            {"label": "private-1", "embeddings": [[1, 0], [0.9, 0.1]]},
            {"label": "private-2", "embeddings": [[0, 1], [0.1, 0.9]]},
        ],
    }]}), encoding="utf-8")
    report = registry_diagnostics(path)
    assert "private-1" not in json.dumps(report)
    assert report["cross_visit_accuracy"] == "not_measured"
    assert report["stores"][0]["samples_with_competing_profiles"] == 4
    assert report["stores"][0]["samples_closer_to_own_profile"] == 4


def test_shadow_gallery_diagnostics_stays_aggregate(tmp_path: Path) -> None:
    path = tmp_path / "shadow.sqlite3"
    store = ShadowFaceGalleryStore(
        path,
        backend_id="adaface-test-rgb-v1",
        min_interval_seconds=0.25,
        max_observations=100,
        require_live_pad=True,
    )
    assert store.record(
        run_id="run", slot_id="A", camera_role="inside", track_id=7,
        track_epoch_frame_index=1,
        frame_index=10, timestamp_ms=1000.0,
        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32), embedding_norm=21.0,
        pad_status="live", pad_live_score=0.99, pad_spoof_score=0.01,
        decision_status="accepted", decision_label="private-name",
        best_label="private-name", best_score=0.72,
        second_label="other-private-name", second_score=0.18, margin=0.54,
        face_bbox=(10, 20, 90, 120), track_bbox=(0, 0, 120, 300),
        pose_direction="FRONT", quality_metrics={"laplacian_var": 80.0},
        association_ambiguous=False,
    )
    store.flush()
    report = shadow_gallery_diagnostics(path)
    encoded = json.dumps(report)
    assert report["observations"] == 1
    assert report["camera_track_encounters"] == 1
    assert report["track_epoch_aware"] is True
    assert report["distinct_accepted_labels"] == 1
    assert report["malformed_vector_rows"] == 0
    assert report["face_side_px"]["median"] == 80.0
    assert "private-name" not in encoded
    assert "other-private-name" not in encoded


def test_review_candidates_selects_only_one_moment_per_camera_track(tmp_path: Path) -> None:
    recording = tmp_path / "20261014_test"
    recording.mkdir()
    sidecar = recording / "samples.jsonl.gz"
    with gzip.open(sidecar, "wt", encoding="utf-8") as stream:
        for index, quality in enumerate((0.4, 0.8, 0.6)):
            track = {
                "track_id": 7, "face_bbox": [0, 0, 110, 110],
                "face_quality_score": quality, "pad_status": "live",
                "decision_status": "unknown",
            }
            stream.write(json.dumps({"sample_index": index, "tracks": {
                "A": {"tracks": [track]}, "B": {"tracks": []},
            }}) + "\n")
    report = review_candidates(tmp_path)
    assert len(report["candidate_moments"]) == 1
    assert report["candidate_moments"][0]["sample_index"] == 1
    assert report["candidate_moments"][0]["track_id"] == 7
    assert "identity_label" not in json.dumps(report)


def test_reviewed_identity_candidates_requires_event_specific_track_evidence(tmp_path: Path) -> None:
    recordings = tmp_path / "recordings"
    reviews = tmp_path / "reviews"

    def write_session(session_id: str, track_id: int, label: str, *, second_label: str | None = None) -> None:
        session = recordings / session_id
        session.mkdir(parents=True)
        rows = []
        for sample_index in range(2):
            tracks = [{
                "track_id": track_id,
                "decision_status": "accepted",
                "decision_label": label,
                "decision_score": 0.64,
            }]
            if second_label is not None:
                tracks.append({
                    "track_id": track_id + 1,
                    "decision_status": "accepted",
                    "decision_label": second_label,
                    "decision_score": 0.55,
                })
            rows.append({"sample_index": sample_index, "tracks": {"A": {"tracks": tracks}, "B": {"tracks": []}}})
        # A tracker-ID reuse/identity change inside the track fragment but
        # outside the human-reviewed source window must not contaminate the
        # event candidate.
        rows.append({"sample_index": 2, "tracks": {"A": {"tracks": [{
            "track_id": track_id,
            "decision_status": "accepted",
            "decision_label": "outside-reviewed-window",
        }]}, "B": {"tracks": []}}})
        (session / "samples.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )

        truth_dir = reviews / session_id
        truth_dir.mkdir(parents=True)
        fragments = [{
            "camera": "inside", "track_id": track_id,
            "start_frame": 0, "end_frame": 10,
        }]
        if second_label is not None:
            fragments.append({
                "camera": "inside", "track_id": track_id + 1,
                "start_frame": 0, "end_frame": 10,
            })
        (truth_dir / "frozen_truth.json").write_text(json.dumps({
            "events": [{
                "event_id": f"event-{session_id}",
                "direction": "entry",
                "start_seconds": 1.0,
                "end_seconds": 2.0,
                "details": {
                    "review_timing": {"source_start_frame": 0, "source_end_frame": 1},
                    "track_fragments": fragments,
                },
            }]
        }), encoding="utf-8")

    write_session("20261001_a", 10, "private-person")
    write_session("20261002_b", 20, "private-person")
    write_session("20261003_c", 30, "wrong-a", second_label="wrong-b")

    report = reviewed_identity_candidates(recordings, reviews)
    encoded = json.dumps(report)
    assert "private-person" not in encoded
    assert "wrong-a" not in encoded
    assert "wrong-b" not in encoded
    assert "outside-reviewed-window" not in encoded
    assert report["reviewed_events_with_recording_sidecars"] == 3
    assert report["events_with_one_event_specific_accepted_identity"] == 2
    assert report["events_with_conflicting_accepted_identities"] == 1
    assert report["cross_day_candidate_count"] == 1
    candidate = report["cross_day_candidates"][0]
    assert candidate["days"] == ["20261001", "20261002"]
    assert candidate["events"][0]["accepted_live_score"]["median"] == 0.64
    assert [event["track_refs"] for event in candidate["events"]] == [
        [{
            "camera": "A", "track_id": 10, "start_frame": 0, "end_frame": 1,
            "track_start_frame": 0, "track_end_frame": 10,
        }],
        [{
            "camera": "A", "track_id": 20, "start_frame": 0, "end_frame": 1,
            "track_start_frame": 0, "track_end_frame": 10,
        }],
    ]


def test_known_visit_candidates_collapses_cached_rows_and_hides_labels(tmp_path: Path) -> None:
    def write_session(session_id: str, label: str, *, pad_status: str = "live") -> None:
        session = tmp_path / session_id
        session.mkdir()
        (session / "manifest.json").write_text(json.dumps({
            "review_summary": {"known_count": 1, "known_labels": [label]},
        }), encoding="utf-8")
        rows = []
        for sample_index in range(4):
            rows.append({
                "sample_index": sample_index,
                "tracks": {
                    "A": {"tracks": [{
                        "track_id": 7,
                        "decision_status": "accepted",
                        "decision_label": label,
                        "decision_score": 0.61 + sample_index * 0.01,
                        "pad_status": pad_status,
                        "match_frame_index": 100,
                        "pose_direction": "FRONT",
                        "face_bbox": [10, 20, 90, 120],
                    }]},
                    "B": {"tracks": []},
                },
            })
        (session / "samples.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

    write_session("20261005_first", "private-person")
    write_session("20261006_second", "private-person")
    write_session("20261007_ambiguous", "other-private", pad_status="ambiguous")
    skipped = tmp_path / "20261008_unknown_only"
    skipped.mkdir()
    (skipped / "manifest.json").write_text(json.dumps({
        "review_summary": {"known_count": 0, "known_labels": []},
    }), encoding="utf-8")
    (skipped / "samples.jsonl").write_text("", encoding="utf-8")

    report = known_visit_candidates(tmp_path)
    encoded = json.dumps(report)
    assert "private-person" not in encoded
    assert "other-private" not in encoded
    assert report["sessions_seen"] == 4
    assert report["sessions_scanned_for_known_evidence"] == 3
    assert report["multi_day_candidate_count"] == 1
    candidate = report["candidates"][0]
    assert candidate["days"] == ["20261005", "20261006"]
    assert candidate["camera_track_encounters"] == 2
    assert len(candidate["visits"]) == 2
    assert candidate["visits"][0]["unique_match_frames"] == 1
    assert candidate["visits"][0]["accepted_live_score"]["n"] == 4
    assert candidate["visits"][0]["face_side_px"]["median"] == 80.0


def test_runtime_risk_deduplicates_cached_matches_and_hides_labels(tmp_path: Path) -> None:
    session = tmp_path / "20261014_case"
    session.mkdir()
    rows = []

    def track(track_id: int, label: str, score: float, match_frame: int, *,
              status: str = "unknown", bbox: list[int] | None = None,
              face_age: int = 1) -> dict:
        return {
            "track_id": track_id,
            "bbox": bbox or [0, 0, 100, 200],
            "candidate_label": label,
            "candidate_score": score,
            "candidate_margin": 0.08,
            "match_frame_index": match_frame,
            "decision_status": status,
            "pad_status": "live",
            "pad_live_score": 0.9,
            "pad_spoof_score": 0.1,
            "face_bbox": [10, 20, 50, 80],
            "face_age_frames": face_age,
            "face_blur_score": 12.0,
            "face_brightness_score": 100.0,
            "pose_direction": "FRONT",
        }

    # The same completed match is repeated across recorder rows; it counts once.
    rows.append({"sample_index": 0, "tracks": {"A": {"tracks": [
        track(1, "private-a", 0.35, 10),
        track(2, "private-a", 0.36, 11, bbox=[300, 0, 400, 200]),
    ]}, "B": {"tracks": []}}})
    rows.append({"sample_index": 1, "tracks": {"A": {"tracks": [
        track(1, "private-a", 0.35, 10, face_age=9),
        track(2, "private-a", 0.36, 11, bbox=[300, 0, 400, 200], face_age=9),
    ]}, "B": {"tracks": []}}})
    # A later face result on track 1 changes the nearest candidate.
    rows.append({"sample_index": 2, "tracks": {"A": {"tracks": [
        track(1, "private-b", 0.55, 12, status="accepted"),
        track(3, "private-b", 0.54, 13, status="accepted", bbox=[500, 0, 600, 200]),
    ]}, "B": {"tracks": []}}})
    (session / "samples.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    report = runtime_risk_diagnostics(tmp_path, date_prefixes=("20261014",))
    encoded = json.dumps(report)
    assert "private-a" not in encoded
    assert "private-b" not in encoded
    assert report["candidate_rows"] == 6
    assert report["unique_face_match_results"] == 4
    assert report["tracks_with_multiple_candidate_labels"] == 1
    assert report["candidate_score_counts"]["at_least_0.50"] == 2
    assert report["per_camera"]["A"]["candidate_rows"] == 6
    assert report["per_camera"]["A"]["unique_face_match_results"] == 4
    assert report["per_camera"]["A"]["distinct_session_tracks"] == 3
    assert report["per_camera"]["A"]["face_side_px"]["median"] == 40.0
    assert report["per_camera"]["A"]["face_age_frames"]["median"] == 1.0
    assert report["per_camera"]["A"]["pad_live_score"]["median"] == 0.9
    assert report["per_camera"]["A"]["pose_direction_counts"] == {"FRONT": 4}
    assert report["per_camera"]["B"]["candidate_rows"] == 0
    assert report["per_camera"]["B"]["unique_face_match_results"] == 0
    assert report["same_candidate_low_overlap_track_pairs_at_0_30"] == 2
    assert report["simultaneous_low_overlap_pairs_both_accepted_same_identity"] == 1
