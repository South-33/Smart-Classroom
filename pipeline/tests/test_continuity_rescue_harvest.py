from __future__ import annotations

import json
from pathlib import Path

import pipeline.validation.run_continuity_rescue_harvest as harvest


def _session(
    root: Path,
    name: str,
    *,
    retention: str,
    group: str,
    reasons: list[str],
    rows: list[dict],
    state: str = "complete",
    engine_run_id: str = "run-current",
) -> Path:
    session = root / name
    session.mkdir(parents=True)
    manifest = {
        "state": state,
        "started_at": name,
        "samples_file": "samples.jsonl",
        "metadata": {
            "engine_run_id": engine_run_id,
            "event_group_id": group,
            "retention_class": retention,
            "trigger_reasons": reasons,
        },
    }
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    (session / "camera_a.mp4").write_bytes(name.encode())
    return session


def _set_timing(session: Path, *, finished_at: str, duration_seconds: float) -> None:
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["finished_at"] = finished_at
    manifest["duration_seconds"] = duration_seconds
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _row(*tracks: dict) -> dict:
    return {"tracks": {"A": {"tracks": list(tracks)}, "B": {"tracks": []}}}


def _accepted(track_id: int, timestamp_ms: float, label: str) -> dict:
    return {
        "track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "bbox": [10, 10, 100, 200],
        "decision_status": "accepted",
        "decision_label": label,
        "is_known": True,
    }


def _candidate(track_id: int, timestamp_ms: float, sources: list[int], *, appearance=None) -> dict:
    return {
        "track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "bbox": [12, 12, 102, 202],
        "decision_status": "unknown",
        "decision_label": None,
        "is_known": False,
        "appearance_recovery_candidate": {"source_track_ids": sources},
        "appearance_identity": appearance,
    }


def test_harvest_uses_only_tagged_groups_and_requires_later_face_truth(tmp_path) -> None:
    _session(
        tmp_path,
        "20260916_010000_context",
        retention="context",
        group="group-1",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_accepted(7, 100.0, "Alice"))],
    )
    _session(
        tmp_path,
        "20260916_010001_event",
        retention="event",
        group="group-1",
        reasons=[harvest.TRIGGER_REASON],
        rows=[
            _row(_candidate(8, 150.0, [7])),
            _row(_accepted(8, 300.0, "Alice")),
        ],
    )
    _session(
        tmp_path,
        "20260916_020000_unrelated",
        retention="event",
        group="group-2",
        reasons=["doorway_person"],
        rows=[_row(_accepted(20, 100.0, "Bob"))],
    )

    result = harvest.harvest(tmp_path)

    assert result["summary"] == {
        "candidate_event_groups": 1,
        "candidate_events": 1,
        "later_face_proven_events": 1,
        "same_cycle_face_events": 0,
        "unproven_events": 0,
        "missing_source_face_truth": 0,
        "missing_candidate_face_truth": 0,
        "same_person": 1,
        "different_person": 0,
        "cpu_abstentions": 1,
        "cpu_wrong_links": 0,
        "promotion_eligible_residuals": 1,
        "hard_negatives": 0,
    }
    event = result["groups"][0]["events"][0]
    assert event["truth_source"] == "independent_later_face"
    assert event["truth_class"] == "same_person"
    assert event["candidate_identity_token"] == event["source_identity_tokens"]["7"]
    assert "Alice" not in json.dumps(result)
    assert "Bob" not in json.dumps(result)


def test_harvest_reports_retained_recording_census_without_opening_samples(tmp_path) -> None:
    background = _session(
        tmp_path,
        "20260916_000000_background",
        retention="background",
        group="",
        reasons=[],
        rows=[],
    )
    _set_timing(background, finished_at="2026-09-16T00:00:10+00:00", duration_seconds=10.0)
    event = _session(
        tmp_path,
        "20260916_000010_event",
        retention="event",
        group="group-exposure",
        reasons=["doorway_person"],
        rows=[],
    )
    _set_timing(event, finished_at="2026-09-16T00:00:30+00:00", duration_seconds=20.0)
    active = _session(
        tmp_path,
        "20260916_000030_active",
        retention="background",
        group="",
        reasons=[],
        rows=[],
        state="recording",
    )
    _set_timing(active, finished_at="", duration_seconds=99.0)

    result = harvest.harvest(tmp_path)
    census = result["retained_recording_census"]
    assert census["closed_sessions_scanned"] == 2
    assert census["active_sessions_excluded"] == 1
    assert census["retained_recording_coverage_seconds"] == 30.0
    assert census["activity_linked_sessions"] == 1
    assert census["activity_linked_coverage_seconds"] == 20.0
    assert census["earliest_retained_started_at"] == "20260916_000000_background"
    assert census["latest_retained_finished_at"] == "2026-09-16T00:00:30+00:00"
    assert census["candidate_tagged_sessions"] == 0
    assert census["candidate_observation_state"] == "activity_observed_without_candidate_tags"
    assert census["retention_classes"] == {"background": 1, "event": 1}


def test_engine_run_scope_changes_census_without_hiding_older_tagged_evidence(tmp_path) -> None:
    old = _session(
        tmp_path,
        "20260915_230000_old",
        retention="event",
        group="old-group",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_candidate(8, 150.0, [7]))],
        engine_run_id="run-old",
    )
    _set_timing(old, finished_at="2026-09-15T23:10:00+00:00", duration_seconds=600.0)
    current = _session(
        tmp_path,
        "20260916_020000_current",
        retention="background",
        group="",
        reasons=[],
        rows=[],
        engine_run_id="run-current",
    )
    _set_timing(current, finished_at="2026-09-16T02:05:00+00:00", duration_seconds=300.0)

    result = harvest.harvest(tmp_path, census_engine_run_id="run-current")

    assert result["census_engine_run_id"] == "run-current"
    assert [group["event_group_id"] for group in result["groups"]] == ["old-group"]
    census = result["retained_recording_census"]
    assert census["closed_sessions_scanned"] == 1
    assert census["retained_recording_coverage_seconds"] == 300.0
    assert census["activity_linked_sessions"] == 0
    assert census["activity_linked_coverage_seconds"] == 0.0
    assert census["candidate_tagged_sessions"] == 0
    assert census["candidate_observation_state"] == "no_retained_activity_sessions"


def test_current_engine_run_id_reads_live_status_contract(tmp_path) -> None:
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"engine_run_id": "run-live"}), encoding="utf-8")
    assert harvest.current_engine_run_id(status) == "run-live"


def test_different_person_link_is_wrong_link_and_same_cycle_face_is_not_later(tmp_path) -> None:
    _session(
        tmp_path,
        "20260916_030000_event",
        retention="event",
        group="group-negative",
        reasons=[harvest.TRIGGER_REASON],
        rows=[
            _row(_accepted(7, 100.0, "Alice")),
            _row(
                _candidate(
                    8,
                    150.0,
                    [7],
                    appearance={"label": "Alice", "source_track_id": 7, "status": "provisional"},
                )
            ),
            _row(_accepted(8, 250.0, "Bob")),
        ],
    )
    _session(
        tmp_path,
        "20260916_040000_event",
        retention="event",
        group="group-same-cycle",
        reasons=[harvest.TRIGGER_REASON],
        rows=[
            _row(_accepted(17, 100.0, "Carol")),
            _row({**_candidate(18, 150.0, [17]), **_accepted(18, 150.0, "Carol"), "appearance_recovery_candidate": {"source_track_ids": [17]}}),
        ],
    )

    result = harvest.harvest(tmp_path)
    by_group = {group["event_group_id"]: group for group in result["groups"]}
    negative = by_group["group-negative"]["events"][0]
    assert negative["truth_source"] == "independent_later_face"
    assert negative["truth_class"] == "different_person"
    assert negative["cpu_appearance_outcome"] == "wrong_link"
    same_cycle = by_group["group-same-cycle"]["events"][0]
    assert same_cycle["truth_source"] == "same_cycle_face"
    assert result["summary"]["later_face_proven_events"] == 1
    assert result["summary"]["same_cycle_face_events"] == 1
    assert result["summary"]["hard_negatives"] == 1


def test_harvest_reports_why_candidate_truth_is_unproven(tmp_path) -> None:
    _session(
        tmp_path,
        "20260916_050000_missing-source",
        retention="event",
        group="group-missing-source",
        reasons=[harvest.TRIGGER_REASON],
        rows=[
            _row(_candidate(8, 150.0, [7])),
            _row(_accepted(8, 300.0, "Alice")),
        ],
    )
    _session(
        tmp_path,
        "20260916_060000_missing-candidate",
        retention="event",
        group="group-missing-candidate",
        reasons=[harvest.TRIGGER_REASON],
        rows=[
            _row(_accepted(17, 100.0, "Bob")),
            _row(_candidate(18, 150.0, [17])),
        ],
    )

    result = harvest.harvest(tmp_path)

    assert result["summary"]["candidate_events"] == 2
    assert result["summary"]["unproven_events"] == 2
    assert result["summary"]["missing_source_face_truth"] == 1
    assert result["summary"]["missing_candidate_face_truth"] == 1
    assert result["summary"]["promotion_eligible_residuals"] == 0


def test_freeze_copies_whole_candidate_group_and_hashes_files(tmp_path) -> None:
    recording_root = tmp_path / "recordings"
    freeze_root = tmp_path / "frozen"
    source = _session(
        recording_root,
        "20260916_050000_event",
        retention="event",
        group="group-freeze",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_candidate(8, 150.0, [7]))],
    )

    result = harvest.harvest(recording_root, freeze_root=freeze_root)

    frozen = result["groups"][0]["frozen_media"][0]
    copied = freeze_root / "group-freeze" / source.name / "camera_a.mp4"
    assert copied.read_bytes() == source.name.encode()
    file_rows = {row["path"]: row for row in frozen["files"]}
    key = f"{source.name}/camera_a.mp4"
    assert file_rows[key]["sha256"] == harvest._sha256(copied)


def test_freeze_is_immutable_across_reruns(tmp_path) -> None:
    recording_root = tmp_path / "recordings"
    freeze_root = tmp_path / "frozen"
    source = _session(
        recording_root,
        "20260916_053000_event",
        retention="event",
        group="group-immutable",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_candidate(8, 150.0, [7]))],
    )

    first = harvest.harvest(recording_root, freeze_root=freeze_root)
    frozen = freeze_root / "group-immutable" / source.name / "camera_a.mp4"
    first_bytes = frozen.read_bytes()
    frozen_rows = first["groups"][0]["frozen_media"][0]["files"]
    camera_path = f"{source.name}/camera_a.mp4"
    first_hash = next(row["sha256"] for row in frozen_rows if row["path"] == camera_path)

    (source / "camera_a.mp4").write_bytes(b"mutated-after-freeze")
    second = harvest.harvest(recording_root, freeze_root=freeze_root)

    assert frozen.read_bytes() == first_bytes
    second_rows = second["groups"][0]["frozen_media"][0]["files"]
    second_hash = next(row["sha256"] for row in second_rows if row["path"] == camera_path)
    assert second_hash == first_hash


def test_frozen_sidecars_own_truth_after_first_freeze(tmp_path) -> None:
    recording_root = tmp_path / "recordings"
    freeze_root = tmp_path / "frozen"
    source = _session(
        recording_root,
        "20260916_054000_event",
        retention="event",
        group="group-frozen-truth",
        reasons=[harvest.TRIGGER_REASON],
        rows=[
            _row(_accepted(7, 100.0, "Alice")),
            _row(_candidate(8, 150.0, [7])),
            _row(_accepted(8, 300.0, "Alice")),
        ],
    )

    first = harvest.harvest(recording_root, freeze_root=freeze_root)
    first_event = first["groups"][0]["events"][0]
    assert first_event["truth_class"] == "same_person"

    # Recorder storage is mutable by design until retention removes it. A later
    # repair/backfill must not rewrite evidence that was already frozen.
    (source / "samples.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                _row(_accepted(7, 100.0, "Alice")),
                _row(_candidate(8, 150.0, [7])),
                _row(_accepted(8, 300.0, "Bob")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    second = harvest.harvest(recording_root, freeze_root=freeze_root)
    second_event = second["groups"][0]["events"][0]
    assert second_event == first_event
    assert second["summary"] == first["summary"]


def test_since_session_avoids_opening_old_groups(tmp_path) -> None:
    _session(
        tmp_path,
        "20260915_000000_old",
        retention="event",
        group="old",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_candidate(8, 150.0, [7]))],
    )
    _session(
        tmp_path,
        "20260916_000000_new",
        retention="event",
        group="new",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_candidate(18, 150.0, [17]))],
    )

    result = harvest.harvest(tmp_path, since_session="20260916")
    assert [group["event_group_id"] for group in result["groups"]] == ["new"]


def test_harvest_skips_candidate_group_until_all_sessions_are_closed(tmp_path) -> None:
    _session(
        tmp_path,
        "20260916_060000_context",
        retention="context",
        group="group-active",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_accepted(7, 100.0, "Alice"))],
    )
    active = _session(
        tmp_path,
        "20260916_060001_event",
        retention="event",
        group="group-active",
        reasons=[harvest.TRIGGER_REASON],
        rows=[_row(_candidate(8, 150.0, [7]))],
        state="recording",
    )

    assert harvest.harvest(tmp_path)["summary"]["candidate_event_groups"] == 0

    manifest_path = active / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["state"] = "complete"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert harvest.harvest(tmp_path)["summary"]["candidate_event_groups"] == 1
