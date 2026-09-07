from __future__ import annotations

from pipeline.validation.experiments.passage_research.archive_dataset_harness import (
    build_review_queue,
    build_synthetic_reference,
    import_reviewed_truth,
    merge_label_ledger,
    merge_seed_truth,
    read_label_ledger,
    update_label,
    write_label_ledger,
)


def _group(key: str, *, peak: int = 1, fps: float = 15.0, events: int = 1) -> dict:
    return {
        "group_key": key,
        "event_group_id": key,
        "session_ids": [f"{key}-s1"],
        "sessions": [
            {
                "session_id": f"{key}-s1",
                "playable": True,
                "target_fps": fps,
                "duration_seconds": 20.0,
            }
        ],
        "started_at": "2026-09-01T00:00:00+00:00",
        "coverage_seconds": 20.0,
        "max_fps": fps,
        "max_peak_people": peak,
        "dropped_pairs": 0,
        "event_count": events,
    }


def _event(group: str, status: str, direction: str, *, confidence: float = 0.95) -> dict:
    return {
        "weak_event_key": f"{group}::p0",
        "group_key": group,
        "event_id": "p0",
        "status": status,
        "direction": direction,
        "confidence": confidence,
        "weak_label_tier": "manual_review" if status == "expired" else "high_confidence_replay_priority",
        "event_local_max_fps": 15.0,
        "event_local_peak_people": 1,
        "event_session_ids": [f"{group}-s1"],
    }


def test_review_queue_stratifies_passage_and_no_passage_cases() -> None:
    groups = [
        _group("ce", peak=2),
        _group("cx"),
        _group("ee", peak=3),
        _group("ex"),
        _group("np", peak=4, events=0),
    ]
    corpus = {
        "summary": {},
        "groups": groups,
        "events": [
            _event("ce", "confirmed", "entry"),
            _event("cx", "confirmed", "exit"),
            _event("ee", "expired", "entry"),
            _event("ex", "expired", "exit"),
        ],
        "people_without_passage_review_pool": [
            {**groups[-1], "review_priority": 20.0}
        ],
    }
    queue = build_review_queue(corpus, limit=5)
    assert queue["selected_count"] == 5
    assert queue["selected_by_bucket"] == {
        "confirmed_entry": 1,
        "confirmed_exit": 1,
        "expired_entry": 1,
        "expired_exit": 1,
        "people_without_passage": 1,
    }
    assert all(item["truth_contract"].startswith("review paired") for item in queue["items"])


def test_review_queue_rejects_low_rate_or_unplayable_media() -> None:
    low = _group("low", fps=15)
    dead = _group("dead")
    dead["sessions"][0]["playable"] = False
    corpus = {
        "summary": {},
        "groups": [low, dead],
        "events": [
            {**_event("low", "confirmed", "entry"), "event_local_max_fps": 5.0},
            _event("dead", "confirmed", "exit"),
        ],
        "people_without_passage_review_pool": [],
    }
    queue = build_review_queue(corpus, limit=10)
    assert queue["selected_count"] == 0


def test_no_passage_queue_requires_contiguous_high_rate_review_coverage() -> None:
    short = _group("short", peak=18, fps=2.0, events=0)
    short["max_fps"] = 15.0
    short["sessions"].append(
        {
            "session_id": "short-hi",
            "playable": True,
            "target_fps": 15.0,
            "duration_seconds": 0.5,
        }
    )
    useful = _group("useful", peak=4, fps=15.0, events=0)
    useful["sessions"][0]["duration_seconds"] = 12.0
    corpus = {
        "summary": {},
        "groups": [short, useful],
        "events": [],
        "people_without_passage_review_pool": [short, useful],
    }
    queue = build_review_queue(corpus, limit=10)
    assert queue["selected_count"] == 1
    item = queue["items"][0]
    assert item["review_id"] == "group:useful"
    assert item["preferred_review_session_id"] == "useful-s1"
    assert item["max_high_rate_session_seconds"] == 12.0


def test_label_ledger_preserves_existing_review_and_adds_new_pending() -> None:
    queue = {
        "items": [
            {
                "review_id": "event:g1::p0",
                "group_key": "g1",
                "session_ids": ["s1"],
                "kind": "weak_event",
                "bucket": "confirmed_entry",
                "event_session_ids": ["s1"],
                "weak_label": {"event_id": "p0"},
            },
            {
                "review_id": "group:g2",
                "group_key": "g2",
                "session_ids": ["s2"],
                "kind": "people_without_passage",
                "bucket": "people_without_passage",
            },
        ]
    }
    existing = [
        {
            "review_id": "event:g1::p0",
            "group_key": "g1",
            "session_ids": ["s1"],
            "status": "reviewed",
            "truth_source": "paired_video_and_timing_only",
            "crossings": [{"direction": "entry"}],
            "noncrossing": False,
        }
    ]
    rows = merge_label_ledger(queue, existing)
    assert len(rows) == 2
    by_id = {row["review_id"]: row for row in rows}
    assert by_id["event:g1::p0"]["status"] == "reviewed"
    assert by_id["event:g1::p0"]["crossings"] == [{"direction": "entry"}]
    assert by_id["event:g1::p0"]["selection_source"] == "old_production_weak_event"
    assert by_id["event:g1::p0"]["independent_validation_eligible"] is False
    assert by_id["group:g2"]["status"] == "pending"
    assert by_id["group:g2"]["truth_source"] == "paired_video_and_timing_only"
    assert by_id["group:g2"]["selection_source"] == "old_production_no_passage_pool"
    assert by_id["group:g2"]["exhaustive_for_crossing_truth"] is False


def test_label_ledger_prunes_stale_pending_but_keeps_reviewed_truth() -> None:
    queue = {"items": []}
    existing = [
        {"review_id": "group:stale", "status": "pending", "crossings": []},
        {
            "review_id": "group:reviewed",
            "status": "reviewed",
            "crossings": [],
            "noncrossing": True,
        },
    ]
    rows = merge_label_ledger(queue, existing)
    assert [row["review_id"] for row in rows] == ["group:reviewed"]


def test_synthetic_reference_exposes_real_stress_mechanisms() -> None:
    crowd = _group("crowd", peak=3, events=2)
    quiet = _group("quiet", peak=1, events=0)
    corpus = {
        "groups": [crowd, quiet],
        "events": [
            _event("crowd", "expired", "entry"),
            {**_event("crowd", "expired", "exit"), "weak_event_key": "crowd::p1", "event_id": "p1"},
        ],
    }
    queue = {"items": []}
    reference = build_synthetic_reference(corpus, queue)
    assert reference["peak_people_distribution"] == {"1": 1, "3_plus": 1}
    assert reference["mechanism_prevalence"]["multi_person_overlap"] == 1
    assert reference["mechanism_prevalence"]["multiple_handoff_hypotheses"] == 1
    assert reference["mechanism_prevalence"]["handoff_expiry_or_noncrossing"] == 1
    assert reference["mechanism_prevalence"]["visible_person_without_passage"] == 1


def test_update_label_is_atomic_and_rejects_contradictory_truth(tmp_path) -> None:
    path = tmp_path / "labels.jsonl"
    write_label_ledger(
        path,
        [
            {
                "review_id": "event:g1::p0",
                "status": "pending",
                "truth_source": "paired_video_and_timing_only",
                "crossings": [],
                "noncrossing": None,
            }
        ],
    )
    updated = update_label(
        path,
        review_id="event:g1::p0",
        crossings=[
            {
                "direction": "entry",
                "time_window_utc": ["2026-09-05T08:42:08.460+00:00", "2026-09-05T08:42:08.710+00:00"],
            }
        ],
        noncrossing=False,
        crowding="easy",
        review_confidence="high",
        truth_window_start_utc="2026-09-05T08:41:53.710+00:00",
        truth_window_end_utc="2026-09-05T08:42:23.710+00:00",
        exhaustive_for_crossing_truth=True,
        notes="paired A/B review",
    )
    assert updated["status"] == "reviewed"
    assert updated["crossings"][0]["direction"] == "entry"
    assert updated["truth_window_start_utc"] == "2026-09-05T08:41:53.710000+00:00"
    assert updated["truth_window_end_utc"] == "2026-09-05T08:42:23.710000+00:00"
    assert updated["exhaustive_for_crossing_truth"] is True
    assert read_label_ledger(path) == [updated]
    assert not path.with_suffix(".jsonl.tmp").exists()

    try:
        update_label(
            path,
            review_id="event:g1::p0",
            crossings=[{"direction": "entry"}],
            noncrossing=True,
            crowding="easy",
            review_confidence="high",
        )
    except ValueError as exc:
        assert "both noncrossing" in str(exc)
    else:
        raise AssertionError("contradictory truth update should fail")

    try:
        update_label(
            path,
            review_id="event:g1::p0",
            crossings=[],
            noncrossing=True,
            crowding="easy",
            review_confidence="high",
            exhaustive_for_crossing_truth=True,
        )
    except ValueError as exc:
        assert "explicit reviewed time window" in str(exc)
    else:
        raise AssertionError("exhaustive truth without a review window should fail")


def test_import_reviewed_truth_maps_windows_and_marks_duplicate_sessions(tmp_path) -> None:
    corpus = {
        "groups": [
            {
                **_group("g1", peak=2),
                "event_group_id": "eg1",
                "session_ids": ["s1"],
            }
        ]
    }
    first = tmp_path / "first.json"
    first.write_text(
        '''{
          "truth_id":"first",
          "frozen_before_candidate_replay":true,
          "candidate_blind":true,
          "windows":[{
            "window_id":"w1",
            "event_group_id":"eg1",
            "anchor_session_id":"s1",
            "exhaustive":true,
            "easy_or_crowded":"crowded",
            "window_start_utc":"2026-09-05T01:00:00+00:00",
            "window_end_utc":"2026-09-05T01:00:20+00:00",
            "crossings":[{"truth_id":"t1","direction":"entry","time_window_utc":["2026-09-05T01:00:05+00:00","2026-09-05T01:00:06+00:00"]}]
          }]
        }''',
        encoding="utf-8",
    )
    second = tmp_path / "second.json"
    second.write_text(
        '''{
          "truth_id":"second",
          "crossings":[{
            "truth_id":"t2",
            "anchor_session_id":"s1",
            "direction":"entry",
            "peak_people":2,
            "time_window_local":"2026-09-05T08:00:05+07:00/2026-09-05T08:00:06+07:00"
          }]
        }''',
        encoding="utf-8",
    )
    rows = import_reviewed_truth(corpus, [first, second])
    assert len(rows) == 2
    assert rows[0]["group_key"] == "g1"
    assert rows[0]["crowding"] == "crowded"
    assert rows[0]["crossings"][0]["direction"] == "entry"
    assert rows[0]["exhaustive_for_crossing_truth"] is True
    assert len(rows[0]["source_truth_sha256"]) == 64
    assert rows[1]["overlaps_imported_review_id"] == rows[0]["review_id"]
    assert rows[1]["crossings"][0]["time_window_utc"] == [
        "2026-09-05T01:00:05+00:00",
        "2026-09-05T01:00:06+00:00",
    ]


def test_import_reviewed_truth_supports_blind_negative_units(tmp_path) -> None:
    corpus = {
        "groups": [
            {
                **_group("g1"),
                "session_ids": ["s1"],
            }
        ]
    }
    truth_path = tmp_path / "negative.json"
    truth_path.write_text(
        '\ufeff' + '''{
          "truth_id":"blind_negative",
          "frozen_before_v30_replay":true,
          "review_protocol":{"candidate_blind":true},
          "units":[{
            "unit_id":"W001",
            "session_ids":["s1"],
            "target_fps":15.0,
            "crossings":[],
            "exhaustive_for_crossing_truth":true
          }]
        }''',
        encoding="utf-8",
    )
    rows = import_reviewed_truth(corpus, [truth_path])
    assert len(rows) == 1
    assert rows[0]["review_id"] == "seed:blind_negative:unit:W001"
    assert rows[0]["noncrossing"] is True
    assert rows[0]["candidate_blind"] is True
    assert rows[0]["frozen_before_candidate_replay"] is True
    assert rows[0]["target_fps"] == 15.0
    assert rows[0]["exhaustive_for_crossing_truth"] is True


def test_merge_seed_truth_never_overwrites_existing_row() -> None:
    existing = [{"review_id": "seed:x", "status": "manually_corrected"}]
    seeds = [
        {"review_id": "seed:x", "status": "reviewed"},
        {"review_id": "seed:y", "status": "reviewed"},
    ]
    rows = merge_seed_truth(existing, seeds)
    by_id = {row["review_id"]: row for row in rows}
    assert by_id["seed:x"]["status"] == "manually_corrected"
    assert by_id["seed:y"]["status"] == "reviewed"


def test_synthetic_reference_summarizes_reviewed_truth() -> None:
    corpus = {"groups": [_group("g1")], "events": []}
    labels = [
        {
            "status": "reviewed",
            "truth_source": "paired_video_and_timing_only",
            "crossings": [{"direction": "entry"}],
            "noncrossing": False,
            "crowding": "crowded",
        },
        {
            "status": "reviewed",
            "truth_source": "paired_video_and_timing_only",
            "crossings": [],
            "noncrossing": True,
            "crowding": "easy",
        },
    ]
    reference = build_synthetic_reference(corpus, {"items": []}, labels=labels)
    assert reference["reviewed_truth"] == {
        "review_units": 2,
        "crossings": 1,
        "noncrossing_units": 1,
        "direction_distribution": {"entry": 1},
        "crowding_distribution": {"crowded": 1, "easy": 1},
    }
