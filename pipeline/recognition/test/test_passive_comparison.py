from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np
import pytest

from pipeline.recognition.candidate_gallery import (
    CandidateFaceStore, candidate_review_payload, candidate_profile_export, delete_candidate_profile,
    record_source_confirmations,
)
from pipeline.recognition.identity import EnrollmentRecord, EnrollmentRegistry, EnrollmentSample, EnrollmentStore
from pipeline.recognition.pilot_gallery_eval import compare_collected_profiles
from pipeline.recording.library import SITE_TIME_ZONE


BACKEND = "adaface-test-rgb-v1"


def _vector(angle: float) -> np.ndarray:
    return np.asarray([math.cos(math.radians(angle)), math.sin(math.radians(angle))], dtype=np.float32)


def _capture(tmp_path, visits: list[tuple[int, float, list[float]]]):
    path = tmp_path / "faces.sqlite3"
    store = CandidateFaceStore(path, backend_id=BACKEND, min_interval_seconds=.35)
    epoch = datetime(2026, 10, 16, 8, tzinfo=SITE_TIME_ZONE).timestamp()
    for track, timestamp, angles in visits:
        for index, angle in enumerate(angles):
            assert store.record(
                run_id="run", slot_id="A", camera_role="inside", track_id=track,
                track_epoch_frame_index=track, frame_index=track * 100 + index,
                timestamp_ms=timestamp + index * 1000,
                embedding=_vector(angle), embedding_norm=20,
                aligned_face=np.random.default_rng(track * 30 + index).integers(60, 180, (112, 112, 3), dtype=np.uint8),
                pad_status="live", pad_live_score=.99, decision_status="accepted", best_score=.95,
                face_bbox=(0, 0, 112, 112), track_bbox=(0, 0, 300, 500),
                quality_metrics={"capture_view": "center", "inter_eye_distance_px": 45},
                association_ambiguous=False,
            )
    store.close()
    import sqlite3
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE captures SET created_at=?", (epoch,))
    registry_path = tmp_path / "registry.json"
    reference = EnrollmentStore([
        EnrollmentRecord("Alice", [_vector(0)]), EnrollmentRecord("Bob", [_vector(90)]),
    ], embedding_backend=BACKEND)
    EnrollmentRegistry({BACKEND: reference}).save(registry_path)
    return path, registry_path


def _compare(path, registry, **kwargs):
    return compare_collected_profiles(path, registry, attendance_path=path.parent / "missing-attendance.sqlite3", **kwargs)


def _confirmed_sources(path, registry, person_for_track, *, bucket="candidate_center", limit=None):
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT track_id,embedding,face_sha256 FROM captures ORDER BY rowid").fetchall()
    samples = {}
    for track, raw, digest in rows[:limit]:
        sample = EnrollmentSample(np.frombuffer(raw, dtype='<f4').copy(), bucket=bucket,
            source_sha256=digest, source_session_id="operator-reviewed-session", source_media_manifest_hash="a" * 64)
        samples.setdefault(person_for_track[track], []).append(sample)
    records = [EnrollmentRecord(person, [s.embedding for s in sources], samples=sources)
               for person, sources in samples.items()]
    EnrollmentRegistry({BACKEND: EnrollmentStore(records, embedding_backend=BACKEND)}).save(registry)


def test_normal_naming_provenance_exposes_mixed_automatic_group_without_changing_it(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1]), (2, 10000, [2, 3])])
    automatic = [p['encounter_ids'] for p in _compare(path, registry)['profiles']]
    _confirmed_sources(path, registry, {1: "Alice", 2: "Bob"})
    before = path.read_bytes(), registry.read_bytes()
    report = _compare(path, registry)
    assert [p['encounter_ids'] for p in report['profiles']] == automatic
    proof = report['operator_source_confirmations']
    assert proof['confirmed_captures'] == 4
    assert proof['profiles_with_different_confirmed_people'] == 1
    assert proof['fully_confirmed_single_person_profiles'] == 0
    assert (path.read_bytes(), registry.read_bytes()) == before


def test_normal_naming_provenance_finds_duplicate_fragments_and_leaves_partial_review_unknown(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1]), (2, 1000, [2, 3])])
    _confirmed_sources(path, registry, {1: "Alice", 2: "Alice"})
    proof = _compare(path, registry)['operator_source_confirmations']
    assert proof['fully_confirmed_single_person_profiles'] == 2
    assert len(proof['confirmed_duplicate_profiles'][0]['profile_ids']) == 2
    _confirmed_sources(path, registry, {1: "Alice", 2: "Alice"}, limit=1)
    report = _compare(path, registry)
    assert report['operator_source_confirmations']['confirmed_captures'] == 1
    assert not any(p['fully_confirmed_single_person'] for p in report['profiles'])
    # An exact guided-source hash does not mean a passive face was reviewed.
    _confirmed_sources(path, registry, {1: "Alice", 2: "Alice"}, bucket="center")
    assert _compare(path, registry)['operator_source_confirmations']['confirmed_captures'] == 0


def test_conflicting_names_for_one_exact_source_do_not_become_identity_truth(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1])])
    _confirmed_sources(path, registry, {1: "Alice"}, limit=1)
    saved = EnrollmentRegistry.load(registry)
    alice = saved.stores[BACKEND].records[0]
    saved.stores[BACKEND].records.append(EnrollmentRecord("Bob", alice.embeddings, samples=alice.samples))
    saved.save(registry)
    report = _compare(path, registry)
    proof = report['operator_source_confirmations']
    assert proof['sources_with_conflicting_names'] == 1
    assert proof['confirmed_captures'] == 0
    assert proof['profiles_with_different_confirmed_people'] == 0
    assert not report['profiles'][0]['fully_confirmed_single_person']


def test_naming_receipts_score_pre_naming_snapshot_and_follow_canonical_rename(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1]), (2, 10000, [2, 3]), (3, 20000, [4, 5])])
    frozen = tmp_path / "before-naming.sqlite3"
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(frozen)) as target:
        source.backup(target)
    encounters = candidate_review_payload(path)["encounters"]
    members = [row["encounter_id"] for row in encounters]
    source_ids = [capture["capture_id"] for row in encounters for capture in row["captures"]]
    exported = candidate_profile_export(path, members[0], confirmed_encounter_ids=members, capture_ids=source_ids)
    _confirmed_sources(path, registry, {1: "Alice", 2: "Alice", 3: "Alice"}, limit=5)
    automatic = [profile["encounter_ids"] for profile in _compare(frozen, registry)["profiles"]]
    assert _compare(frozen, registry)["operator_source_confirmations"]["confirmed_captures"] == 5
    record_source_confirmations(path, {
        "backend_id": BACKEND, "source_session_id": "operator-reviewed-session",
        "source_media_manifest_hash": "a" * 64, "reviewed_source_sha256s": exported["reviewed_source_sha256s"],
    })
    delete_candidate_profile(path, members[0], confirmed_encounter_ids=members)
    before = frozen.read_bytes(), path.read_bytes(), registry.read_bytes()
    report = _compare(frozen, registry, confirmations_path=path)
    proof = report["operator_source_confirmations"]
    assert proof["confirmed_captures"] == 6
    assert proof["retained_review_receipts"] == 6
    assert proof["receipts_without_canonical_session"] == 0
    assert proof["fully_confirmed_single_person_profiles"] == 1
    assert [profile["encounter_ids"] for profile in report["profiles"]] == automatic
    assert (frozen.read_bytes(), path.read_bytes(), registry.read_bytes()) == before
    saved = EnrollmentRegistry.load(registry)
    saved.stores[BACKEND].records[0].label = "Renamed"
    for sample in saved.stores[BACKEND].records[0].samples:
        sample.bucket = "frontal"  # Explicit review may bind to existing guided enrollment.
    saved.save(registry)
    report = _compare(frozen, registry, confirmations_path=path)
    assert report["profiles"][0]["operator_confirmed_labels"] == ["Renamed"]
    assert report["operator_source_confirmations"]["confirmed_captures"] == 6
    # Copied display names are not permanent person IDs. Without the canonical
    # session binding, an old receipt cannot label a new identity with that name.
    saved.stores[BACKEND].records[0].samples = []
    saved.save(registry)
    proof = _compare(frozen, registry, confirmations_path=path)["operator_source_confirmations"]
    assert proof["confirmed_captures"] == 0
    assert proof["receipts_without_canonical_session"] == 6


@pytest.mark.parametrize("field,value", [
    ("backend_id", "different-backend"),
    ("source_session_id", "different-session"),
    ("source_media_manifest_hash", "b" * 64),
])
def test_naming_receipts_require_exact_canonical_publication_binding(tmp_path, field, value):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1])])
    frozen = tmp_path / "before-naming.sqlite3"
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(frozen)) as target:
        source.backup(target)
    _confirmed_sources(path, registry, {1: "Alice"}, limit=1)
    encounter = candidate_review_payload(path)["encounters"][0]
    publication = {"backend_id": BACKEND, "source_session_id": "operator-reviewed-session",
                   "source_media_manifest_hash": "a" * 64,
                   "reviewed_source_sha256s": [capture["face_sha256"] for capture in encounter["captures"]]}
    publication[field] = value
    record_source_confirmations(path, publication)
    delete_candidate_profile(path, encounter["encounter_id"])
    proof = _compare(frozen, registry, confirmations_path=path)["operator_source_confirmations"]
    assert proof["confirmed_captures"] == 1  # Only the independently retained registry source.
    assert proof["receipts_without_canonical_session"] == 2


def test_known_visitors_collect_anonymously_and_compare_without_mutating_enrollment(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1])])
    before = (path.read_bytes(), registry.read_bytes())
    report = _compare(path, registry, day="2026-10-16")
    assert report["verdict_counts"] == {"consistent_reference_match": 1}
    assert report["profiles"][0]["clear_reference_votes"] == {"Alice": 2}
    assert report["profiles"][0]["captures"][0]["competing_enrolled_label"] == "Bob"
    assert report["identity_accuracy_established"] is False
    assert (path.read_bytes(), registry.read_bytes()) == before
    assert _compare(path, registry, day="2026-10-17")["current_contract_captures"] == 0


def test_one_collected_profile_can_expose_conflicting_named_reference_matches(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1]), (2, 10000, [49, 50])])
    reference = EnrollmentStore([EnrollmentRecord("Alice", [_vector(0)]), EnrollmentRecord("Bob", [_vector(50)])], embedding_backend=BACKEND)
    EnrollmentRegistry({BACKEND: reference}).save(registry)
    report = _compare(path, registry)
    assert report["verdict_counts"] == {"possible_mixed_people": 1}
    assert report["profiles"][0]["clear_reference_votes"] == {"Alice": 2, "Bob": 2}


def test_separate_profiles_matching_one_reference_are_flagged_for_inspection(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [-25, -24]), (2, 1000, [24, 25])])
    report = _compare(path, registry)
    assert report["verdict_counts"] == {"consistent_reference_match": 2}
    assert report["possible_duplicate_profiles"][0]["reference_label"] == "Alice"
    assert len(report["possible_duplicate_profiles"][0]["profile_ids"]) == 2


def test_reused_enrollment_pixels_cannot_score_as_independent_matches(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1])])
    source_hash = candidate_review_payload(path)["encounters"][0]["captures"][0]["face_sha256"]
    reference = EnrollmentStore([EnrollmentRecord("Alice", [_vector(0)], samples=[EnrollmentSample(_vector(0), source_sha256=source_hash)])], embedding_backend=BACKEND)
    EnrollmentRegistry({BACKEND: reference}).save(registry)
    report = _compare(path, registry)
    assert report["verdict_counts"] == {"uncertain": 1}
    assert sum(capture["excluded_reason"] == "already_an_enrollment_source" for capture in report["profiles"][0]["captures"]) == 1


def test_named_references_never_influence_anonymous_group_membership(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1]), (2, 10000, [2, 3])])
    first = _compare(path, registry)["profiles"]
    EnrollmentRegistry({BACKEND: EnrollmentStore([EnrollmentRecord("Other person", [_vector(90)])], embedding_backend=BACKEND)}).save(registry)
    second = _compare(path, registry)["profiles"]
    assert [item["encounter_ids"] for item in first] == [item["encounter_ids"] for item in second]
    assert second[0]["verdict"] == "uncertain"


def test_rejected_images_keep_diagnostics_without_voting_on_enrollment_quality(tmp_path):
    import sqlite3

    path, registry = _capture(tmp_path, [(1, 1000, [0, 1, 2])])
    with sqlite3.connect(path) as database:
        capture_id, raw = database.execute("SELECT capture_id,quality_json FROM captures ORDER BY frame_index DESC LIMIT 1").fetchone()
        metrics = json.loads(raw)
        metrics["aligned_min_half_luma"] = 5
        database.execute("UPDATE captures SET quality_json=?,embedding=? WHERE capture_id=?",
                         (json.dumps(metrics), _vector(90).astype('<f4').tobytes(), capture_id))
    report = _compare(path, registry)
    profile = report["profiles"][0]
    assert profile["verdict"] == "consistent_reference_match"
    assert profile["clear_reference_votes"] == {"Alice": 2}
    assert report["quality_eligible_captures"] == 2
    assert report["eligible_reference_outcomes"] == {"clear_reference_match": 2}
    rejected = next(capture for capture in profile["captures"] if not capture["eligible"])
    assert rejected["closest_enrolled_label"] == "Bob"
    assert rejected["clearly_separated"] is True
    with sqlite3.connect(path) as database:
        database.execute("UPDATE captures SET quality_json=?", (json.dumps(metrics),))
    report = _compare(path, registry)
    assert report["verdict_counts"] == {"no_eligible_captures": 1}
    assert report["profiles"][0]["clear_reference_votes"] == {}
    assert report["profiles_ready_to_review"] == 0
    assert report["possible_duplicate_profiles"] == []


def test_old_crops_and_incompatible_backends_are_explicit(tmp_path):
    import sqlite3
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1])])
    with sqlite3.connect(path) as database:
        database.execute("UPDATE captures SET quality_json='{}'")
    assert _compare(path, registry)["excluded_old_crops"] == 2
    assert _compare(path, registry)["profiles"] == []
    with sqlite3.connect(path) as database:
        database.execute("UPDATE captures SET quality_json=?,backend_id='other'", (json.dumps({"capture_contract": "native-alignment-footprint-v2"}),))
    report = _compare(path, registry)
    assert report["profiles"][0]["captures"][0]["excluded_reason"] == "no_compatible_enrollment"
    assert report["reference_registry_sha256"] == hashlib.sha256(registry.read_bytes()).hexdigest()


def test_high_similarity_to_two_competitors_stays_uncertain(tmp_path):
    path, registry = _capture(tmp_path, [(1, 1000, [1, 1])])
    EnrollmentRegistry({BACKEND: EnrollmentStore([
        EnrollmentRecord("Alice", [_vector(0)]), EnrollmentRecord("Bob", [_vector(2)]),
    ], embedding_backend=BACKEND)}).save(registry)
    report = _compare(path, registry)
    assert report["verdict_counts"] == {"uncertain": 1}
    assert all(capture["similarity"] > .99 and not capture["clearly_separated"] for capture in report["profiles"][0]["captures"])


def test_attendance_is_source_bound_context_and_cannot_assign_a_profile(tmp_path, monkeypatch):
    from pipeline.recognition import pilot_gallery_eval as evaluation
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1])])
    epoch = datetime(2026, 10, 16, 8, tzinfo=SITE_TIME_ZONE).timestamp()
    monkeypatch.setattr(evaluation, "read_attendance_events", lambda **_kwargs: {"complete": True, "events": [
        {"identity_label": "Bob", "camera_role": "inside", "track_id": 1, "monotonic_ms": 1000, "occurred_at": epoch},
        {"identity_label": "Alice", "camera_role": "outside", "track_id": 1, "monotonic_ms": 1000, "occurred_at": epoch},
    ]})
    report = _compare(path, registry)
    assert report["profiles"][0]["attendance_context_labels"] == ["Bob"]
    assert report["profiles"][0]["attendance_reference_disagreement"] is True
    assert report["profiles"][0]["clear_reference_votes"] == {"Alice": 2}


def test_comparison_cli_saves_private_details_and_rejects_source_overwrite(tmp_path, monkeypatch, capsys):
    from pipeline.recognition.pilot_gallery_eval import main
    path, registry = _capture(tmp_path, [(1, 1000, [0, 1])])
    report_path = tmp_path / "comparison.json"
    args = ["pilot_gallery_eval", "compare", str(path), "--registry", str(registry), "--attendance", str(tmp_path / "missing.sqlite3"), "--output"]
    monkeypatch.setattr("sys.argv", [*args, str(report_path)])
    main()
    assert "Alice" not in capsys.readouterr().out
    assert json.loads(report_path.read_text())["profiles"][0]["clear_reference_votes"] == {"Alice": 2}
    original = registry.read_bytes()
    monkeypatch.setattr("sys.argv", [*args, str(registry)])
    with pytest.raises(ValueError, match="overwrite"):
        main()
    assert registry.read_bytes() == original
