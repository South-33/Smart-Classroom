from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
import math
import sqlite3

import numpy as np
import pytest
from PIL import Image

from pipeline.recognition.candidate_profiles import CAPTURE_CONTRACT
from pipeline.recognition.half_lifecycle_review import (
    _contact_sheets,
    _grouped_contact_sheets,
    _recording_context_caption,
    _recording_context_by_capture,
    _review_window_summary,
    _sheet,
    _unresolved_sheet,
    _visit_nominations,
    prepare_packet,
    review_plan,
    review_window,
    score_physical_return_visits,
    score_reviewed_return_purity,
    score_third_visit_convergence,
)
from pipeline.recording.library import SITE_TIME_ZONE


def test_recording_context_uses_exact_saved_frame_key(tmp_path) -> None:
    recordings = tmp_path / "recordings"
    session = recordings / "20261104_141500_deadbeef"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "target_fps": 15.0,
                "metadata": {
                    "engine_run_id": "run-a",
                    "retention_class": "background",
                    "sampling_reasons": ["useful_face_capture"],
                },
                "videos": {"A": "camera-a.mp4", "B": "camera-b.mp4"},
                "timing": {
                    "index_file": "timing.jsonl",
                    "anchor": {
                        "monotonic_ns": "1000000000",
                        "wall_unix_ns": "2000000000000",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (session / "timing.jsonl").write_text(
        json.dumps(
            {
                "sample_index": 4,
                "video_index": 4,
                "encoded_at_seconds": 0.267,
                "pairing_quality": "engine_dispatch",
                "cameras": {
                    "A": {
                        "frame_key": "run-a:A:123",
                        "source_offset_ms": 500.0,
                    },
                    "B": {"frame_key": "run-a:B:456"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    created_at = datetime(2026, 11, 4, 14, 15, 20, tzinfo=SITE_TIME_ZONE).timestamp()
    rows = [
        {
            "capture_id": "capture-a",
            "run_id": "run-a",
            "slot_id": "A",
            "frame_index": 123,
            "created_at": created_at,
            "timestamp_ms": 1500.0,
        }
    ]
    # Two faces in one native frame must retain independent context links.
    rows.append({**rows[0], "capture_id": "capture-b"})
    rows.append({**rows[0], "capture_id": "capture-c", "frame_index": 124})
    rows.append({**rows[0], "capture_id": "capture-d", "frame_index": 124})
    events = [{"representative_capture_id": row["capture_id"]} for row in rows]

    contexts, summary = _recording_context_by_capture(rows, events, recordings)
    assert contexts["capture-a"] == contexts["capture-b"]
    assert contexts["capture-c"] == contexts["capture-d"]
    assert contexts["capture-c"]["match_kind"] == "nearest"

    assert summary == {
        "available": True,
        "requested": 4,
        "found": 4,
        "exact": 2,
        "nearest": 2,
        "missing": 0,
        "candidate_sessions_scanned": 1,
    }
    assert contexts["capture-a"] == {
        "session_id": session.name,
        "slot_id": "A",
        "frame_key": "run-a:A:123",
        "match_kind": "exact",
        "frame_delta": 0,
        "source_time_delta_ms": 0.0,
        "sample_index": 4,
        "video_index": 4,
        "encoded_at_seconds": 0.267,
        "video_file": "camera-a.mp4",
        "target_fps": 15.0,
        "retention_class": "background",
        "sampling_reasons": ["useful_face_capture"],
        "pairing_quality": "engine_dispatch",
        "source_wall_unix_ms": 2000500.0,
        "dashboard_path": (
            "/?page=recordings&session=20261104_141500_deadbeef"
            "&at=0.267000&wall=2000500.000"
        ),
    }


def test_recording_context_does_not_guess_when_exact_frame_is_missing(tmp_path) -> None:
    recordings = tmp_path / "recordings"
    session = recordings / "20261104_141500_deadbeef"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "target_fps": 2.0,
                "metadata": {"engine_run_id": "run-a", "retention_class": "background"},
                "timing": {
                    "index_file": "timing.jsonl",
                    "anchor": {
                        "monotonic_ns": "1000000000",
                        "wall_unix_ns": "2000000000000",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (session / "timing.jsonl").write_text(
        json.dumps(
            {
                "sample_index": 1,
                "video_index": 1,
                "encoded_at_seconds": 0.5,
                "cameras": {
                    "A": {
                        "frame_key": "run-a:A:999",
                        "source_offset_ms": 10_000.0,
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    created_at = datetime(2026, 11, 4, 14, 15, 20, tzinfo=SITE_TIME_ZONE).timestamp()

    contexts, summary = _recording_context_by_capture(
        [
            {
                "capture_id": "capture-a",
                "run_id": "run-a",
                "slot_id": "A",
                "frame_index": 123,
                "created_at": created_at,
                "timestamp_ms": 1500.0,
            }
        ],
        [{"representative_capture_id": "capture-a"}],
        recordings,
    )

    assert contexts == {}
    assert summary["found"] == 0
    assert summary["exact"] == 0
    assert summary["nearest"] == 0
    assert summary["missing"] == 1


def test_recording_context_uses_nearest_same_run_camera_frame(tmp_path) -> None:
    recordings = tmp_path / "recordings"
    session = recordings / "20261104_141500_deadbeef"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "target_fps": 2.0,
                "metadata": {"engine_run_id": "run-a", "retention_class": "background"},
                "videos": {"A": "camera-a.mp4"},
                "timing": {
                    "index_file": "timing.jsonl",
                    "anchor": {
                        "monotonic_ns": "1000000000",
                        "wall_unix_ns": "2000000000000",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (session / "timing.jsonl").write_text(
        json.dumps(
            {
                "sample_index": 3,
                "video_index": 3,
                "encoded_at_seconds": 1.5,
                "pairing_quality": "engine_dispatch",
                "cameras": {
                    "A": {
                        "frame_key": "run-a:A:500",
                        "source_offset_ms": 500.0,
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    created_at = datetime(2026, 11, 4, 14, 15, 20, tzinfo=SITE_TIME_ZONE).timestamp()

    contexts, summary = _recording_context_by_capture(
        [
            {
                "capture_id": "capture-a",
                "run_id": "run-a",
                "slot_id": "A",
                "frame_index": 123,
                "created_at": created_at,
                "timestamp_ms": 1600.0,
            }
        ],
        [{"representative_capture_id": "capture-a"}],
        recordings,
    )

    assert summary["exact"] == 0
    assert summary["nearest"] == 1
    assert summary["missing"] == 0
    assert contexts["capture-a"]["match_kind"] == "nearest"
    assert contexts["capture-a"]["frame_delta"] == 377
    assert contexts["capture-a"]["source_time_delta_ms"] == 100.0
    assert contexts["capture-a"]["encoded_at_seconds"] == 1.5
    assert contexts["capture-a"]["dashboard_path"] == (
        "/?page=recordings&session=20261104_141500_deadbeef"
        "&at=1.500000&wall=2000500.000"
    )


def test_recording_context_caption_keeps_match_kind_visible() -> None:
    assert _recording_context_caption(
        {
            "recording_context": {
                "session_id": "20261104_141500_deadbeef",
                "slot_id": "A",
                "encoded_at_seconds": 12.34,
                "target_fps": 15.0,
                "match_kind": "exact",
                "frame_delta": 0,
                "source_time_delta_ms": 0.0,
            }
        }
    ) == "video=20261104_141500_deadbeef A @12.3s 15fps exact"
    assert _recording_context_caption(
        {
            "recording_context": {
                "session_id": "20261104_141500_deadbeef",
                "slot_id": "B",
                "encoded_at_seconds": 5.0,
                "target_fps": 2.0,
                "match_kind": "nearest",
                "frame_delta": 42,
                "source_time_delta_ms": 1400.0,
            }
        }
    ) == "video=20261104_141500_deadbeef B @5.0s 2fps nearest 1.4s/42f"


def test_profile_sheet_reserves_header_space_for_creation_context(tmp_path) -> None:
    face = BytesIO()
    Image.new("RGB", (112, 112), "white").save(face, format="PNG")
    with sqlite3.connect(tmp_path / "gallery.sqlite3") as database:
        database.execute(
            "CREATE TABLE captures (capture_id TEXT PRIMARY KEY, face_png BLOB, "
            "run_id TEXT, slot_id TEXT, frame_index INTEGER, track_bbox_json TEXT)"
        )
        database.execute(
            "CREATE TABLE capture_scenes (run_id TEXT, slot_id TEXT, frame_index INTEGER, "
            "source_width INTEGER, source_height INTEGER, jpeg BLOB, sha256 TEXT)"
        )
        database.execute(
            "INSERT INTO captures VALUES (?,?,?,?,?,?)",
            ("capture-a", face.getvalue(), "run-a", "A", 1, "null"),
        )
        profile = {
            "profile_id": "half:0001",
            "state": "provisional",
            "encounter_ids": ["encounter-a"],
            "reference_capture_ids": ["capture-a"],
            "representative_capture_ids": ["capture-a"],
            "minimum_return_score": None,
        }
        plain = tmp_path / "plain.jpg"
        contextual = tmp_path / "contextual.jpg"
        _sheet(database, profile, plain)
        _sheet(database, profile, contextual, subtitle="created 11-04 14:15:20  video=x")

    with Image.open(plain) as plain_image, Image.open(contextual) as contextual_image:
        assert contextual_image.width == plain_image.width
        assert contextual_image.height == plain_image.height + 14


def test_unresolved_sheet_keeps_no_candidate_capture_visible(tmp_path) -> None:
    face = BytesIO()
    Image.new("RGB", (112, 112), "white").save(face, format="PNG")
    with sqlite3.connect(tmp_path / "gallery.sqlite3") as database:
        database.execute(
            "CREATE TABLE captures (capture_id TEXT PRIMARY KEY, face_png BLOB, "
            "run_id TEXT, slot_id TEXT, frame_index INTEGER, track_bbox_json TEXT)"
        )
        database.execute(
            "CREATE TABLE capture_scenes (run_id TEXT, slot_id TEXT, frame_index INTEGER, "
            "source_width INTEGER, source_height INTEGER, jpeg BLOB, sha256 TEXT)"
        )
        database.execute(
            "INSERT INTO captures VALUES (?,?,?,?,?,?)",
            ("capture-a", face.getvalue(), "run-a", "A", 1, "null"),
        )
        output = tmp_path / "unresolved.jpg"
        _unresolved_sheet(
            database,
            {
                "encounter_id": "encounter-a",
                "reason": "no_identity_grade_capture",
                "representative_capture_id": "capture-a",
                "created_at": 1.0,
                "top_half_score": None,
            },
            None,
            output,
        )

    assert output.is_file()


def test_contact_sheets_group_case_images_without_rewriting_sources(tmp_path) -> None:
    sources = []
    for index in range(7):
        path = tmp_path / f"case-{index}.jpg"
        Image.new("RGB", (900, 390), "white").save(path)
        sources.append(path)

    count = _contact_sheets(
        sources,
        tmp_path / "overview",
        stem="returns",
    )

    assert count == 2
    assert (tmp_path / "overview" / "returns-01.jpg").is_file()
    assert (tmp_path / "overview" / "returns-02.jpg").is_file()
    assert all(path.is_file() for path in sources)


def test_grouped_contact_sheets_keep_review_groups_intact(tmp_path) -> None:
    groups = []
    index = 0
    for size in (4, 4, 3):
        group = []
        for _ in range(size):
            path = tmp_path / f"case-{index}.jpg"
            Image.new("RGB", (900, 390), "white").save(path)
            group.append(path)
            index += 1
        groups.append(group)

    count = _grouped_contact_sheets(
        groups,
        tmp_path / "overview",
        stem="visits",
        per_sheet=6,
    )

    assert count == 3
    assert (tmp_path / "overview" / "visits-03.jpg").is_file()


def test_visit_nominations_group_by_half_key_but_do_not_assert_identity() -> None:
    window = {
        "events": [
            {
                "encounter_id": "a",
                "created_at": 0.0,
                "action": "unresolved",
                "target": None,
                "top_half_profile_id": "half:0001",
            },
            {
                "encounter_id": "b",
                "created_at": 19 * 60.0,
                "action": "match_locked",
                "target": "half:0001",
            },
            {
                "encounter_id": "c",
                "created_at": 20 * 60.0,
                "action": "match_locked",
                "target": "half:0002",
            },
            {
                "encounter_id": "d",
                "created_at": 5 * 3600.0,
                "action": "match_locked",
                "target": "half:0001",
            },
            {
                "encounter_id": "e",
                "created_at": 5 * 3600.0 + 1,
                "action": "unresolved",
                "target": None,
                "top_half_profile_id": None,
            },
            {
                "encounter_id": "full",
                "created_at": 5 * 3600.0 + 2,
                "action": "match_full",
                "target": "full:student",
            },
        ]
    }

    groups, unassigned, mapping = _visit_nominations(window)

    assert [group["encounter_ids"] for group in groups] == [
        ["a", "b"],
        ["c"],
        ["d"],
    ]
    assert [group["nomination_id"] for group in groups] == ["V01", "V02", "V03"]
    assert groups[0]["candidate_profile_id"] == "half:0001"
    assert groups[0]["span_seconds"] == 19 * 60.0
    assert groups[0]["review_only"] is True
    assert groups[0]["asserts_same_person"] is False
    assert unassigned == ["e"]
    assert mapping == {"a": "V01", "b": "V01", "c": "V02", "d": "V03"}


def test_review_window_summary_keeps_counts_not_case_lists() -> None:
    window = {
        "start": 1.0,
        "end": 2.0,
        "encounters": 4,
        "action_counts": {"match_locked": 1, "unresolved": 3},
        "half_returns": [{"encounter_id": "return"}],
        "half_return_count": 1,
        "creations": [],
        "creation_count": 0,
        "full_matches": [],
        "full_match_count": 0,
        "unresolved": [{"encounter_id": "u1"}],
        "unresolved_count": 3,
    }

    assert _review_window_summary(window) == {
        "start": 1.0,
        "end": 2.0,
        "encounters": 4,
        "action_counts": {"match_locked": 1, "unresolved": 3},
        "half_return_count": 1,
        "creation_count": 0,
        "full_match_count": 0,
        "unresolved_count": 3,
        "visit_nomination_count": 0,
        "nominated_encounter_count": 0,
        "unassigned_visit_encounter_count": 0,
    }


def _row(index: int, angle: float, *, encounter: str) -> dict:
    vector = np.array(
        [math.cos(math.radians(angle)), math.sin(math.radians(angle))],
        dtype="<f4",
    )
    return {
        "capture_id": f"S{index:04d}",
        "encounter_id": encounter,
        "created_at": float(index),
        "capture_sequence": index,
        "run_id": "run-a",
        "slot_id": "A",
        "timestamp_ms": float(index * 1000),
        "embedding": vector.tobytes(),
        "embedding_dim": 2,
        "embedding_norm": 25.0,
        "backend_id": "test",
        "face_bbox_json": "[0,0,112,112]",
        "face_sha256": f"sha-{index}",
        "quality_json": json.dumps({
            "aligned_laplacian_var": 80,
            "aligned_mean_luma": 110,
            "aligned_min_half_luma": 110,
            "aligned_max_half_luma": 110,
            "aligned_black_clip_ratio": 0,
            "aligned_white_clip_ratio": 0,
            "aligned_chroma_noise_ratio": 0,
            "inter_eye_distance_px": 45,
            "capture_view": "center",
            "capture_contract": CAPTURE_CONTRACT,
        }),
    }


def test_review_plan_ranks_locked_low_score_profiles_and_cross_profile_risk() -> None:
    rows = [
        _row(1, 0, encounter="a-root"),
        _row(2, 2, encounter="a-root"),
        _row(3, 1, encounter="a-return"),
        _row(4, 15, encounter="b-root"),
        _row(5, 16, encounter="b-root"),
    ]
    lifecycle = {
        "half_profile_states": [
            {
                "profile_id": "half:0001",
                "state": "locked",
                "encounter_ids": ["a-root", "a-return"],
                "reference_capture_ids": ["S0001", "S0002"],
            },
            {
                "profile_id": "half:0002",
                "state": "provisional",
                "encounter_ids": ["b-root"],
                "reference_capture_ids": ["S0004", "S0005"],
            },
        ],
        "trace": [
            {
                "encounter_id": "a-root",
                "target": "half:0001",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 2,
                "half_best": [],
                "full_best": [],
            },
            {
                "encounter_id": "a-return",
                "target": "half:0001",
                "created_here": False,
                "action": "lock_half",
                "reason": "independent_return_confirms_mature_profile",
                "strong": 1,
                "half_best": [["half:0001", 0.47]],
                "full_best": [],
            },
            {
                "encounter_id": "b-root",
                "target": "half:0002",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 2,
                "half_best": [["half:0001", 0.2]],
                "full_best": [],
            },
        ],
    }

    plan = review_plan(rows, lifecycle)

    assert [profile["profile_id"] for profile in plan["profiles"]] == [
        "half:0001",
        "half:0002",
    ]
    assert plan["profiles"][0]["minimum_return_score"] == 0.47
    assert plan["profiles"][0]["representative_capture_ids"] == [
        "S0001",
        "S0003",
    ]
    assert plan["pair_risks"][0]["left_profile_id"] == "half:0001"
    assert plan["pair_risks"][0]["right_profile_id"] == "half:0002"
    assert plan["pair_risks"][0]["maximum_similarity"] > 0.9
    assert plan["pair_risks"][0]["physical_overlap"] is False
    assert plan["nearest_pair_risks"] == plan["pair_risks"]


def test_review_plan_marks_same_exposure_profiles_as_physically_different() -> None:
    left_first = _row(1, 0, encounter="left")
    left_last = _row(2, 2, encounter="left")
    right_first = _row(3, 90, encounter="right")
    right_last = _row(4, 92, encounter="right")
    left_first["timestamp_ms"] = 1000.0
    left_last["timestamp_ms"] = 3000.0
    right_first["timestamp_ms"] = 2000.0
    right_last["timestamp_ms"] = 4000.0
    lifecycle = {
        "half_profile_states": [
            {
                "profile_id": "half:0001",
                "state": "provisional",
                "encounter_ids": ["left"],
                "reference_capture_ids": ["S0001", "S0002"],
            },
            {
                "profile_id": "half:0002",
                "state": "provisional",
                "encounter_ids": ["right"],
                "reference_capture_ids": ["S0003", "S0004"],
            },
        ],
        "trace": [],
    }

    plan = review_plan(
        [left_first, left_last, right_first, right_last],
        lifecycle,
    )

    assert len(plan["pair_risks"]) == 1
    risk = plan["pair_risks"][0]
    assert risk["physical_overlap"] is True
    assert risk["overlap_examples"] == [
        {
            "left_encounter_id": "left",
            "right_encounter_id": "right",
            "run_id": "run-a",
            "slot_id": "A",
        }
    ]


def test_review_plan_surfaces_unresolved_near_miss_without_routing_it() -> None:
    rows = [
        _row(1, 0, encounter="root"),
        _row(2, 2, encounter="root"),
        _row(3, 4, encounter="near-miss"),
    ]
    lifecycle = {
        "half_profile_states": [
            {
                "profile_id": "half:0001",
                "state": "locked",
                "encounter_ids": ["root"],
                "reference_capture_ids": ["S0001", "S0002"],
            }
        ],
        "trace": [
            {
                "encounter_id": "root",
                "target": "half:0001",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 2,
                "half_best": [],
                "full_best": [],
            },
            {
                "encounter_id": "near-miss",
                "target": None,
                "created_here": False,
                "action": "unresolved",
                "reason": "half_identity_gray_zone",
                "strong": 1,
                "half_best": [["half:0001", 0.61]],
                "full_best": [["registry:0000", 0.12]],
            },
        ],
    }

    plan = review_plan(rows, lifecycle)

    assert plan["unresolved_risks"] == [
        {
            "encounter_id": "near-miss",
            "reason": "half_identity_gray_zone",
            "strong": 1,
            "representative_capture_id": "S0003",
            "top_half_profile_id": "half:0001",
            "top_half_score": 0.61,
            "half_best": [("half:0001", 0.61)],
            "full_best": [("registry:0000", 0.12)],
        }
    ]


def test_third_visit_convergence_excludes_unresolved_people_and_scores_chronology() -> None:
    rows = [
        _row(1, 0, encounter="a1"),
        _row(2, 0, encounter="a2"),
        _row(3, 0, encounter="a3"),
        _row(4, 0, encounter="b1"),
        _row(5, 0, encounter="b2"),
        _row(6, 0, encounter="b3"),
        _row(7, 0, encounter="c1"),
        _row(8, 0, encounter="c2"),
        _row(9, 0, encounter="c3"),
    ]
    profiles = [
        {"profile_id": "half:0001", "encounter_ids": ["a1", "a2", "a3"]},
        {"profile_id": "half:0002", "encounter_ids": ["b1", "b3"]},
        {"profile_id": "half:0003", "encounter_ids": ["b2"]},
        {"profile_id": "half:0004", "encounter_ids": ["c1", "c2"]},
        {"profile_id": "half:0005", "encounter_ids": ["c3"]},
    ]

    result = score_third_visit_convergence(
        rows,
        profiles,
        confirmed_same_groups=[["half:0002", "half:0003"]],
        unresolved_groups=[["half:0004", "half:0005"]],
    )

    assert result["scored_people"] == 2
    assert result["unmentioned_profiles"] == 1
    assert result["successful_people"] == 1
    assert result["failed_people"] == 1
    assert result["convergence_rate"] == 0.5
    assert result["unresolved_people_excluded"] == 1
    assert result["failures"] == [
        {
            "profiles": ["half:0002", "half:0003"],
            "visits": 3,
            "first_visit_profiles": ["half:0002", "half:0003", "half:0002"],
            "success": False,
        }
    ]


@pytest.mark.parametrize("invalid", [{"minimum_visits": True}, {"confirmed_same_groups": {}}])
def test_invalid_review_cannot_relax_convergence(invalid) -> None:
    partition = {"confirmed_same_groups": [], "unresolved_groups": []}
    with pytest.raises(ValueError):
        score_third_visit_convergence([], [], **{**partition, **invalid})


def test_review_partition_json_accepts_utf8_bom(tmp_path) -> None:
    partition = tmp_path / "partition.json"
    partition.write_bytes(
        b"\xef\xbb\xbf"
        b'{"confirmed_same_groups": [], "unresolved_groups": []}'
    )

    loaded = json.loads(partition.read_text(encoding="utf-8-sig"))

    assert loaded == {
        "confirmed_same_groups": [],
        "unresolved_groups": [],
    }


def test_reviewed_return_purity_counts_returns_and_zero_error_bound() -> None:
    profiles = [
        {
            "profile_id": "half:0001",
            "admissions": [
                {"created_here": True, "action": "create_provisional"},
                {"created_here": False, "action": "match_provisional"},
                {"created_here": False, "action": "lock_half"},
            ],
        },
        {
            "profile_id": "half:0002",
            "admissions": [
                {"created_here": True, "action": "create_provisional"},
                {"created_here": False, "action": "match_locked"},
            ],
        },
    ]

    result = score_reviewed_return_purity(
        profiles,
        audited_profile_ids=["half:0001", "half:0002"],
        wrong_return_admissions=0,
    )

    assert result["audited_profiles"] == 2
    assert result["reviewed_return_admissions"] == 3
    assert result["wrong_return_admissions"] == 0
    assert result["observed_wrong_rate"] == 0.0
    assert result["zero_error_one_sided_upper_bound"] == pytest.approx(
        1.0 - 0.05 ** (1.0 / 3)
    )
    assert result["target_statistically_established"] is False
    assert result["independent_zero_error_admissions_needed"] == 2995
    assert result["action_counts"] == {
        "lock_half": 1,
        "match_locked": 1,
        "match_provisional": 1,
    }


def test_reviewed_return_purity_exact_encounters_do_not_grow_with_profile() -> None:
    profiles = [
        {
            "profile_id": "half:0001",
            "admissions": [
                {
                    "encounter_id": "root",
                    "created_here": True,
                    "action": "create_provisional",
                },
                {
                    "encounter_id": "reviewed-return",
                    "created_here": False,
                    "action": "match_locked",
                },
                {
                    "encounter_id": "later-unreviewed-return",
                    "created_here": False,
                    "action": "match_locked",
                },
            ],
        }
    ]

    result = score_reviewed_return_purity(
        profiles,
        audited_return_encounter_ids=["reviewed-return"],
        wrong_return_encounter_ids=[],
    )

    assert result["audit_scope"] == "return_encounters"
    assert result["audited_profiles"] == 1
    assert result["reviewed_return_admissions"] == 1
    assert result["wrong_return_admissions"] == 0
    assert result["action_counts"] == {"match_locked": 1}


def test_reviewed_return_purity_exact_encounters_validate_scope() -> None:
    profiles = [
        {
            "profile_id": "half:0001",
            "admissions": [
                {
                    "encounter_id": "return-a",
                    "created_here": False,
                    "action": "match_locked",
                }
            ],
        }
    ]

    with pytest.raises(ValueError, match="exactly one"):
        score_reviewed_return_purity(
            profiles,
            audited_profile_ids=["half:0001"],
            audited_return_encounter_ids=["return-a"],
        )
    with pytest.raises(ValueError, match="unknown returns"):
        score_reviewed_return_purity(
            profiles,
            audited_return_encounter_ids=["return-missing"],
        )
    with pytest.raises(ValueError, match="not audited returns"):
        score_reviewed_return_purity(
            profiles,
            audited_return_encounter_ids=["return-a"],
            wrong_return_encounter_ids=["return-missing"],
        )


def test_review_cannot_replace_a_packet_under_an_old_score(tmp_path) -> None:
    (tmp_path / "acceptance.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already scored"):
        prepare_packet(tmp_path / "gallery", tmp_path / "registry", tmp_path)


@pytest.mark.parametrize(
    "verdict",
    [
        {},
        {"wrong_return_admissions": False},
        {"wrong_return_admissions": 0.5},
        {"wrong_return_encounter_ids": ""},
        {"wrong_return_admissions": 0, "wrong_return_encounter_ids": ["return-a"]},
    ],
)
def test_purity_requires_an_explicit_error_verdict(verdict) -> None:
    profiles = [{"profile_id": "half:0001", "admissions": [
        {"encounter_id": "return-a", "created_here": False, "action": "match_locked"},
    ]}]
    with pytest.raises(ValueError, match="wrong_return"):
        score_reviewed_return_purity(
            profiles, audited_return_encounter_ids=["return-a"], **verdict
        )


def test_repeated_returns_cannot_certify_population_purity() -> None:
    returns = [f"return-{i}" for i in range(2995)]
    profiles = [{"profile_id": "half:0001", "admissions": [
        {"encounter_id": eid, "created_here": False, "action": "match_locked"}
        for eid in returns
    ]}]
    result = score_reviewed_return_purity(
        profiles, audited_return_encounter_ids=returns, wrong_return_encounter_ids=[]
    )
    assert result["target_statistically_established"] is None
    assert result["independent_bound_meets_target"] is True
    assert result["additional_returns_to_same_profile"] == 2994


def test_physical_return_visits_score_reuse_and_wrong_targets() -> None:
    window = {
        "half_returns": [
            {"encounter_id": "a2", "target": "half:0001"},
            {"encounter_id": "b1", "target": "half:0002"},
            {"encounter_id": "b2", "target": "half:9999"},
        ],
        "creations": [],
        "full_matches": [],
        "unresolved": [
            {"encounter_id": "a1"},
            {"encounter_id": "c1"},
            {"encounter_id": "u1"},
        ],
    }

    result = score_physical_return_visits(
        window,
        reviewed_visits=[
            {
                "visit_id": "visit-a",
                "encounter_ids": ["a1", "a2"],
                "accepted_targets": ["half:0001"],
            },
            {
                "visit_id": "visit-b",
                "encounter_ids": ["b1", "b2"],
                "accepted_targets": ["half:0002"],
            },
            {
                "visit_id": "visit-c",
                "encounter_ids": ["c1"],
                "accepted_targets": ["half:0003"],
            },
        ],
        unresolved_visits=[
            {"visit_id": "visit-u", "encounter_ids": ["u1"]}
        ],
    )

    assert result["scored_visits"] == 3
    assert result["successful_visits"] == 1
    assert result["failed_visits"] == 2
    assert result["reuse_rate"] == pytest.approx(1 / 3)
    assert result["unresolved_visits_excluded"] == 1
    assert result["failures"][0]["visit_id"] == "visit-b"
    assert result["failures"][0]["reused_expected_identity"] is True
    assert result["failures"][0]["wrong_automatic_targets"] == ["half:9999"]
    assert result["failures"][1]["visit_id"] == "visit-c"
    assert result["failures"][1]["reused_expected_identity"] is False


def test_no_crop_and_within_visit_creation_cannot_inflate_return_reuse() -> None:
    window = {
        "start": 100.0, "end": 200.0,
        "half_returns": [
            {"encounter_id": "return", "target": "half:prior"},
            {"encounter_id": "same-visit", "target": "half:new"},
        ],
        "creations": [{"encounter_id": "fragment", "target": "half:new"}],
        "unresolved": [{"encounter_id": "unassigned"}],
    }
    result = score_physical_return_visits(window, reviewed_visits=[
        {"visit_id": "clear", "encounter_ids": ["return"], "accepted_targets": ["half:prior"]},
        {"visit_id": "split", "encounter_ids": ["fragment", "same-visit"], "accepted_targets": ["half:new"]},
        {"visit_id": "miss", "no_retained_capture": True, "encounter_ids": [],
         "observed_at": "1970-01-01T00:01:40+00:00", "accepted_targets": ["half:prior"]},
    ])
    assert result["reuse_rate"] == pytest.approx(1 / 3)
    assert result["visits_without_retained_capture"] == 1
    assert result["visits_with_new_profiles"] == 1
    assert result["unassigned_window_encounters"] == 1
    assert not result["failures"][0]["reused_expected_identity"]
    assert result["failures"][1]["wrong_automatic_targets"] == []


def test_correct_match_does_not_erase_a_new_fragment_in_the_same_visit() -> None:
    window = {
        "half_returns": [{"encounter_id": "a", "target": "half:prior"}],
        "creations": [{"encounter_id": "b", "target": "half:new"}],
    }
    result = score_physical_return_visits(window, reviewed_visits=[{
        "visit_id": "return", "encounter_ids": ["a", "b"],
        "accepted_targets": ["half:prior", "half:new"],
    }])
    assert result["visits"][0]["reused_expected_identity"]
    assert result["reuse_rate"] == 0


@pytest.mark.parametrize("extra", [
    {},
    {"no_retained_capture": True},
    {"no_retained_capture": True, "observed_at": "1970-01-01T00:02:00"},
    {"no_retained_capture": True, "observed_at": "1970-01-01T00:03:20Z"},
    {"no_retained_capture": True, "observed_at": "1970-01-01T00:02:00Z", "encounter_ids": ["a"]},
])
def test_missing_visit_cannot_be_inferred_from_blank_or_invalid_input(extra) -> None:
    with pytest.raises(ValueError):
        score_physical_return_visits(
            {"start": 100, "end": 200, "half_returns": [{"encounter_id": "a", "target": "half:1"}]},
            reviewed_visits=[{"visit_id": "v", "accepted_targets": ["half:1"], **extra}],
        )


@pytest.mark.parametrize("invalid", [
    {"accepted_targets": {"half:0001": False}},
    {"encounter_ids": {"a": False}},
    {"encounter_ids": "a"},
    {"visit_id": ["not-an-id"]},
    {"no_retained_capture": "true"},
])
def test_malformed_review_cannot_score_a_success(invalid) -> None:
    visit = {"visit_id": "v", "encounter_ids": ["a"], "accepted_targets": ["half:0001"]}
    with pytest.raises(ValueError):
        score_physical_return_visits(
            {"half_returns": [{"encounter_id": "a", "target": "half:0001"}]},
            reviewed_visits=[{**visit, **invalid}],
        )


def test_audit_cannot_read_false_values_as_reviewed_encounters() -> None:
    with pytest.raises(ValueError, match="audited_return_encounter_ids"):
        score_reviewed_return_purity(
            [{"profile_id": "p", "admissions": [{"encounter_id": "a", "created_here": False}]}],
            audited_return_encounter_ids={"a": False},
            wrong_return_encounter_ids=[],
        )


def test_visits_can_follow_a_founding_encounter_across_candidate_renumbering() -> None:
    labels = [{"visit_id": "return", "encounter_ids": ["a"], "accepted_targets": ["root:origin"]}]
    event = {"encounter_id": "a", "target_root_encounter_id": "origin"}
    window = {"half_returns": [event]}
    for route in ("half:0002", "half:0001"):
        event["target"] = route
        result = score_physical_return_visits(window, reviewed_visits=labels)
        assert result["half_target_key"] == "founding_encounter"
        assert result["reuse_rate"] == 1
    event["target_root_encounter_id"] = "different"
    assert score_physical_return_visits(window, reviewed_visits=labels)["reuse_rate"] == 0
    del event["target_root_encounter_id"]
    with pytest.raises(ValueError, match="missing founding root"):
        score_physical_return_visits(window, reviewed_visits=labels)
    labels[0]["accepted_targets"].append("half:0001")
    with pytest.raises(ValueError, match="do not mix"):
        score_physical_return_visits(window, reviewed_visits=labels)


def test_physical_return_visits_require_disjoint_window_encounters() -> None:
    window = {
        "half_returns": [{"encounter_id": "a", "target": "half:0001"}],
        "creations": [],
        "full_matches": [],
        "unresolved": [],
    }

    with pytest.raises(ValueError, match="multiple groups"):
        score_physical_return_visits(
            window,
            reviewed_visits=[
                {
                    "visit_id": "visit-a",
                    "encounter_ids": ["a"],
                    "accepted_targets": ["half:0001"],
                }
            ],
            unresolved_visits=[
                {"visit_id": "visit-u", "encounter_ids": ["a"]}
            ],
        )


def test_review_window_filters_full_history_without_changing_routing() -> None:
    rows = [
        _row(1, 0, encounter="root"),
        _row(2, 1, encounter="return"),
        _row(3, 40, encounter="unresolved"),
        _row(4, 80, encounter="new-root"),
        _row(5, 120, encounter="full"),
    ]
    lifecycle = {
        "half_profile_states": [
            {
                "profile_id": "half:0001",
                "state": "locked",
                "encounter_ids": ["root", "return"],
                "reference_capture_ids": ["S0001"],
            },
            {
                "profile_id": "half:0002",
                "state": "provisional",
                "encounter_ids": ["new-root"],
                "reference_capture_ids": ["S0004"],
            },
        ],
        "trace": [
            {
                "encounter_id": "root",
                "target": "half:0001",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 1,
                "half_best": [],
                "full_best": [],
            },
            {
                "encounter_id": "return",
                "target": "half:0001",
                "created_here": False,
                "action": "match_locked",
                "reason": "clear_half_match",
                "strong": 1,
                "half_best": [["half:0001", 0.8]],
                "full_best": [],
            },
            {
                "encounter_id": "unresolved",
                "target": None,
                "created_here": False,
                "action": "unresolved",
                "reason": "half_identity_gray_zone",
                "strong": 1,
                "half_best": [["half:0001", 0.55]],
                "full_best": [],
            },
            {
                "encounter_id": "new-root",
                "target": "half:0002",
                "created_here": True,
                "action": "create_provisional",
                "reason": "consistent_novel_capture_bundle",
                "strong": 1,
                "half_best": [],
                "full_best": [],
            },
            {
                "encounter_id": "full",
                "target": "full:registry:0000",
                "created_here": False,
                "action": "match_full",
                "reason": "clear_full_match",
                "strong": 1,
                "half_best": [],
                "full_best": [["registry:0000", 0.8]],
            },
        ],
    }
    plan = review_plan(rows, lifecycle)

    window = review_window(rows, lifecycle, plan, start=2.0, end=5.0)

    assert window["encounters"] == 3
    assert window["action_counts"] == {
        "create_provisional": 1,
        "match_locked": 1,
        "unresolved": 1,
    }
    assert [event["encounter_id"] for event in window["events"]] == [
        "return",
        "unresolved",
        "new-root",
    ]
    assert window["half_return_count"] == 1
    assert window["half_returns"][0]["target"] == "half:0001"
    assert window["half_returns"][0]["target_root_encounter_id"] == "root"
    assert window["half_returns"][0]["target_score"] == 0.8
    assert window["half_returns"][0]["target_state"] == "locked"
    assert window["half_returns"][0]["target_first_seen_at"] == 1.0
    assert window["half_returns"][0]["target_age_seconds"] == 1.0
    assert window["creation_count"] == 1
    assert window["creations"][0]["target"] == "half:0002"
    assert window["creations"][0]["target_age_seconds"] == 0.0
    assert window["unresolved_count"] == 1
    assert window["unresolved"][0]["encounter_id"] == "unresolved"
    assert window["unresolved"][0]["created_at"] == 3.0
    assert window["unresolved"][0]["top_half_profile_id"] == "half:0001"
    assert window["unresolved"][0]["top_half_state"] == "locked"
    assert window["unresolved"][0]["top_half_first_seen_at"] == 1.0
    assert window["unresolved"][0]["top_half_age_seconds"] == 2.0
    assert window["full_match_count"] == 0


def test_review_window_rejects_reversed_bounds() -> None:
    with pytest.raises(ValueError, match="end must be after start"):
        review_window([], {"trace": []}, {"unresolved_risks": []}, start=5.0, end=5.0)
