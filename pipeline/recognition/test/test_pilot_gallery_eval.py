"""Offline gallery evidence checks; no runtime models, cameras or identity writes."""

from __future__ import annotations

import json
import gzip
import math
from pathlib import Path

import pytest

from pipeline.recognition.pilot_gallery_eval import (
    review_candidates,
    reviewed_identity_candidates,
    known_visit_candidates,
    runtime_risk_diagnostics,
    registry_diagnostics,
)


def test_registry_pose_report_uses_distinct_sources_and_keeps_backends_separate(tmp_path: Path) -> None:
    def vector(angle):
        radians = math.radians(angle)
        return [math.cos(radians), math.sin(radians)]

    person = {
        "label": "private-student", "enabled": True,
        "embeddings": [vector(angle) for angle in (0, 50, 80, 25)],
        "samples": [
            {"bucket": "frontal", "is_template": False},
            {"bucket": "left_34", "is_template": False},
            {"bucket": "left", "is_template": False},
            {"bucket": "template_global", "is_template": True},
        ],
    }
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"stores": [
        {"embedding_backend": "one", "identities": [person]},
        {"embedding_backend": "other", "identities": [{
            "label": "another-private-student", "embeddings": [[1, 0, 0]],
        }]},
    ]}))
    before = path.read_bytes()
    result = registry_diagnostics(path)
    pose = result["stores"][0]["pose_reference_comparison"]
    assert pose["counts"]["source_seed_pairs"] == 3
    assert pose["counts"]["coherent_seed_pairs"] == 2
    assert pose["counts"]["incoherent_seed_pairs"] == 1
    assert pose["counts"]["distinct_held_out_pose_queries"] == 2
    assert pose["counts"]["fixed_pair_passes"] == 0
    assert pose["counts"]["fixed_centroid_passes"] == 1
    assert pose["counts"].get("other_person_probes", 0) == 0
    assert all("template" not in key for key in pose["same_person_pose_similarity"])
    assert "private-student" not in json.dumps(result)
    assert path.read_bytes() == before


def test_registry_holdout_uses_live_margin_and_probes_withheld_identities(tmp_path: Path) -> None:
    def person(prefix, angle):
        return {
            "embeddings": [[math.cos(math.radians(angle + offset)), math.sin(math.radians(angle + offset))]
                           for offset in range(4)],
            "samples": [{"source_sha256": f"{prefix}-{index}"} for index in range(4)],
        }

    path = tmp_path / "registry.json"
    first, second = person("first", 0), person("second", 90)
    path.write_text(json.dumps({"identities": [first, second]}))
    report = registry_diagnostics(path)["stores"][0]["live_admission_holdout"]
    assert report["distinct_source_images"] == 8
    assert report["counts"]["held_out_pair_cases"] == 12
    assert report["counts"]["correct_admissions"] == 12
    assert report["counts"]["wrong_admissions"] == 0
    assert report["counts"]["withheld_identity_cases"] == 12
    assert report["counts"]["withheld_identity_false_admissions"] == 0

    second["embeddings"] = first["embeddings"]
    path.write_text(json.dumps({"identities": [first, second]}))
    report = registry_diagnostics(path)["stores"][0]["live_admission_holdout"]
    assert report["counts"]["abstentions"] == 12
    assert report["counts"]["correct_admissions"] == 0
    assert report["counts"]["withheld_identity_false_admissions"] == 12


def test_registry_holdout_excludes_templates_unbound_reused_and_conflicting_sources(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    person = {
        "embeddings": [[1, 0]] * 9,
        "samples": ([{"source_sha256": f"source-{index}"} for index in range(4)] + [
            {"source_sha256": "source-0"}, {},
            {"source_sha256": "conflict"},
            {"source_sha256": "template", "is_template": True},
            {"source_sha256": "other-template", "is_template": True},
        ]),
    }
    path.write_text(json.dumps({"identities": [person, {
        "embeddings": [[0, 1]], "samples": [{"source_sha256": "conflict"}],
    }]}))
    before = path.read_bytes()
    report = registry_diagnostics(path)["stores"][0]["live_admission_holdout"]
    assert report["distinct_source_images"] == 4
    assert report["counts"]["held_out_pair_cases"] == 6
    assert report["counts"]["duplicate_source_rows_excluded"] == 1
    assert report["counts"]["unbound_source_rows_excluded"] == 1
    assert report["counts"]["conflicting_source_rows_excluded"] == 2
    assert report["counts"]["cases_without_competing_identities"] == 6
    assert report["counts"]["withheld_identity_cases"] == 0
    assert path.read_bytes() == before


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

    rows.append({"sample_index": 0, "tracks": {"A": {"tracks": [
        track(1, "private-a", 0.35, 10),
        track(2, "private-a", 0.36, 11, bbox=[300, 0, 400, 200]),
    ]}, "B": {"tracks": []}}})
    rows.append({"sample_index": 1, "tracks": {"A": {"tracks": [
        track(1, "private-a", 0.35, 10, face_age=9),
        track(2, "private-a", 0.36, 11, bbox=[300, 0, 400, 200], face_age=9),
    ]}, "B": {"tracks": []}}})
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
    assert report["sessions_with_tracks"] == 1
    assert report["latest_track_sessions"] == ["20261014_case"]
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


def test_runtime_match_counts_survive_session_rotation_and_restart(tmp_path: Path) -> None:
    for index, run in enumerate(("one", "one", "other", None, None)):
        folder = tmp_path / f"session_{index}"
        folder.mkdir()
        if run:
            (folder / "manifest.json").write_text(json.dumps({"metadata": {"engine_run_id": run}}))
        tracks = [
            {"track_id": tid, "bbox": [x, 0, x + 30, 80], "match_frame_index": 42,
             "candidate_score": 0.65, "candidate_label": "private", "decision_status": "accepted"}
            for tid, x in ((1, 0), (2, 90))
        ]
        row = json.dumps({"tracks": {"A": {"tracks": tracks}}})
        if index == 1:
            with gzip.open(folder / "samples.jsonl.gz", "wt") as stream:
                stream.write(row)
        else:
            (folder / "samples.jsonl").write_text(row)

    report = runtime_risk_diagnostics(tmp_path)
    assert report["distinct_session_camera_tracks"] == report["candidate_rows"] == 10
    assert report["unique_face_match_results"] == 8
    assert report["per_camera"]["A"]["unique_face_match_results"] == 8
    assert report["simultaneous_low_overlap_pairs_both_accepted_same_identity"] == 4
    assert report["same_candidate_low_overlap_track_pairs_at_0_30"] == 4


def test_incomplete_compression_is_not_a_recording_sidecar(tmp_path: Path) -> None:
    folder = tmp_path / "rotating"
    folder.mkdir()
    (folder / "samples.jsonl.gz.33.tmp").write_bytes(b"unfinished")
    assert runtime_risk_diagnostics(tmp_path)["sessions_with_sidecars"] == 0


def test_collection_audit_deduplicates_across_sessions_and_preserves_missing_evidence(tmp_path: Path) -> None:
    decision = {"source_frame_index": 12, "track_epoch_frame_index": 3, "status": "quality",
                "quality": {"defects": ["Low sharpness"]},
                "seed_reference_count": 2, "seed_similarity_min": 0.73}
    for index, run in enumerate(("one-run", "one-run", "other-run")):
        folder = tmp_path / f"20261020_{index}"
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({"metadata": {"engine_run_id": run}}))
        rows = [{"tracks": {"A": {"tracks": [{"track_id": 7, "face_capture": decision}, {"track_id": 8}]}}}]*2
        (folder / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    report = runtime_risk_diagnostics(tmp_path, date_prefixes=("20261020",))
    collection = report["collection_decisions"]
    assert report["sessions_with_tracks"] == 3
    assert report["latest_track_sessions"] == [
        "20261020_0",
        "20261020_1",
        "20261020_2",
    ]
    assert collection["unique_recorded_sources"] == 2
    assert collection["status_counts"] == {"quality": 2}
    assert collection["quality_defects"] == {"Low sharpness": 2}
    assert collection["track_rows_without_decision"] == 6
    seed = collection["seed_diagnostics"]
    assert seed["sources_with_seed_reference_count"] == 2
    assert seed["seed_reference_count_counts"] == {2: 2}
    assert seed["sources_with_seed_similarity"] == 2
    assert seed["seed_similarity_min"]["median"] == pytest.approx(0.73)
    assert seed["pad_rejected_sources_with_two_seed_references"] == 0
    assert report["unique_face_match_results"] == 0
    with (tmp_path / "20261020_0" / "samples.jsonl").open("a") as output:
        output.write("\n" + json.dumps({"tracks": {"A": {"tracks": [{"track_id": 7, "face_capture": {**decision, "status": "rate"}}]}}}))
    collection = runtime_risk_diagnostics(tmp_path)["collection_decisions"]
    assert collection["sources_with_conflicting_statuses"] == 1
    assert collection["status_counts"] == {"quality": 1}


def test_collection_audit_summarizes_pad_rejected_seed_agreement(tmp_path: Path) -> None:
    folder = tmp_path / "20261102_seed_diag"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps({"metadata": {"engine_run_id": "seed-run"}}),
        encoding="utf-8",
    )
    rows = []
    for frame, similarity in ((101, 0.81), (102, 0.54), (103, None)):
        capture = {
            "source_frame_index": frame,
            "track_epoch_frame_index": 9,
            "status": "pad",
            "pad_status": "ambiguous",
            "seed_reference_count": 2,
            "seed_similarity_min": similarity,
        }
        rows.append(
            {
                "tracks": {
                    "A": {
                        "tracks": [
                            {"track_id": 5, "face_capture": capture},
                        ]
                    }
                }
            }
        )
    (folder / "samples.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    report = runtime_risk_diagnostics(tmp_path)
    seed = report["collection_decisions"]["seed_diagnostics"]
    assert seed["sources_with_seed_reference_count"] == 3
    assert seed["seed_reference_count_counts"] == {2: 3}
    assert seed["sources_with_seed_similarity"] == 2
    assert seed["pad_rejected_sources_with_two_seed_references"] == 2
    assert seed["pad_rejected_two_seed_similarity_at_least_0_60"] == 1
    assert seed["pad_rejected_two_seed_similarity_min"]["median"] == pytest.approx(
        0.675
    )
