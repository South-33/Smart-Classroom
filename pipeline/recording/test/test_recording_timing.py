from __future__ import annotations

from types import SimpleNamespace

import pytest

from pipeline.recording.timing import (
    MAX_AUDIT_SOURCE_GAP_MS,
    audit_source_gap_eligible,
    build_timing_summary,
    capture_clock_anchor,
    TimingIndex,
    timing_row,
    measured_source_cadence,
    verified_audit_source_fps,
)


def test_measured_audit_cadence_counts_distinct_camera_frames() -> None:
    rows = [
        {
            "recorded_monotonic_offset_ms": index * 100,
            "cameras": {
                "A": {"source_offset_ms": index * 100, "frame_key": f"a:{index}"},
                "B": {"source_offset_ms": (index // 2) * 200, "frame_key": f"b:{index // 2}"},
            },
        }
        for index in range(21)
    ]
    cadence = measured_source_cadence(rows)
    assert cadence["verified"] is True
    assert cadence["cameras"]["A"]["measured_fps"] == pytest.approx(10)
    assert cadence["cameras"]["B"]["measured_fps"] == pytest.approx(5)
    assert cadence["cameras"]["B"]["repeated_samples"] == 10

    capture = {
        "marker_present": True, "manifest_declared": True,
        "timing_index_sha256": "a" * 64, "source_cadence": cadence,
    }
    assert verified_audit_source_fps(capture) == pytest.approx(5)
    assert verified_audit_source_fps({**capture, "marker_present": False}) is None
    assert verified_audit_source_fps({**capture, "timing_index_sha256": "bad"}) is None
    assert verified_audit_source_fps({**capture, "source_cadence": {"verified": True}}) is None


def test_buffered_lookback_uses_pair_capture_time_not_writer_speed() -> None:
    rows = [
        {
            "recorded_monotonic_offset_ms": index * 5,
            "pair_source_offset_ms": index * 125 - 8000,
            "cameras": {
                side: {"source_offset_ms": index * 125 - 8000, "frame_key": f"{side}:{index}"}
                for side in ("A", "B")
            },
        }
        for index in range(64)
    ]
    cadence = measured_source_cadence(rows)
    assert cadence["verified"] is True
    assert cadence["cameras"]["A"]["measured_fps"] == pytest.approx(8)
    assert cadence["elapsed_seconds"] == pytest.approx(7.875)
    for row in rows[-5:]:
        row["cameras"]["B"] = rows[-6]["cameras"]["B"]
    stale = measured_source_cadence(rows)
    assert stale["cameras"]["B"]["trailing_source_gap_ms"] == 625
    assert not audit_source_gap_eligible(stale)
    rows[2]["pair_source_offset_ms"] = rows[1]["pair_source_offset_ms"]
    assert not measured_source_cadence(rows)["verified"]
    rows[2].pop("pair_source_offset_ms")
    assert not measured_source_cadence(rows)["verified"]


def test_audit_source_cadence_rejects_missing_or_reused_clock_keys() -> None:
    rows = [
        {
            "recorded_monotonic_offset_ms": index * 100,
            "cameras": {
                side: {"source_offset_ms": index * 100, "frame_key": f"{side}:{index}"}
                for side in ("A", "B")
            },
        }
        for index in range(3)
    ]
    assert measured_source_cadence(rows)["verified"] is True
    rows[1]["cameras"]["B"]["frame_key"] = "B:0"
    assert measured_source_cadence(rows)["verified"] is False


def test_audit_rejects_long_camera_gap_even_if_average_rate_is_high() -> None:
    rows = []
    for index in range(120):
        outside = 19 if 20 <= index < 40 else index
        rows.append({
            "recorded_monotonic_offset_ms": index * 1000 / 15,
            "cameras": {
                "A": {"source_offset_ms": index * 1000 / 15, "frame_key": f"A:{index}"},
                "B": {"source_offset_ms": outside * 1000 / 15, "frame_key": f"B:{outside}"},
            },
        })
    cadence = measured_source_cadence(rows)
    assert cadence["verified"] is True
    assert cadence["cameras"]["A"]["measured_fps"] == pytest.approx(15)
    assert cadence["cameras"]["B"]["measured_fps"] > 10
    assert cadence["cameras"]["B"]["max_source_gap_ms"] > 1_000
    assert audit_source_gap_eligible(cadence) is False
    capture = {
        "marker_present": True, "manifest_declared": True,
        "timing_index_sha256": "f" * 64, "source_cadence": cadence,
    }
    assert verified_audit_source_fps(capture) is None
    accepted = {"verified": True, "cameras": {
        side: {"verified": True, "measured_fps": 15.0,
               "max_source_gap_ms": MAX_AUDIT_SOURCE_GAP_MS}
        for side in ("A", "B")
    }}
    assert audit_source_gap_eligible(accepted) is True
    assert verified_audit_source_fps({**capture, "source_cadence": accepted}) == 15.0


def test_audit_rejects_frozen_final_camera_frame_without_recovery() -> None:
    rows = []
    for index in range(120):
        outside = min(index, 99)
        rows.append({
            "recorded_monotonic_offset_ms": index * 1000 / 15,
            "cameras": {
                "A": {"source_offset_ms": index * 1000 / 15, "frame_key": f"A:{index}"},
                "B": {"source_offset_ms": outside * 1000 / 15, "frame_key": f"B:{outside}"},
            },
        })
    cadence = measured_source_cadence(rows)
    assert cadence["verified"] is True
    assert cadence["cameras"]["B"]["measured_fps"] > 10
    assert cadence["cameras"]["B"]["trailing_source_gap_ms"] > 1000
    assert cadence["cameras"]["B"]["max_source_gap_ms"] > 1000
    assert audit_source_gap_eligible(cadence) is False
    rows[1]["cameras"]["B"]["frame_key"] = "B:1"
    rows[1].pop("recorded_monotonic_offset_ms")
    assert measured_source_cadence(rows)["verified"] is False


def _frame(
    slot: str,
    captured_ns: int,
    published_ns: int | None = None,
    *,
    metadata: dict[str, str] | None = None,
):
    return SimpleNamespace(
        slot_id=slot,
        captured_at_ns=captured_ns,
        published_at_ns=captured_ns + 1_000_000 if published_ns is None else published_ns,
        metadata=dict(metadata or {}),
    )


ANCHOR = {
    "wall_time": "2026-09-05T05:00:00.000+00:00",
    "wall_unix_ns": "1788584400000000000",
    "monotonic_ns": "100000000000",
    "boot_id": "boot-a",
}


def test_clock_anchor_records_sync_provenance_fields() -> None:
    anchor = capture_clock_anchor()

    assert "wall_unix_ns" in anchor
    assert "monotonic_ns" in anchor
    assert "ntp_synchronized" in anchor
    assert "timezone" in anchor


def test_retrospective_frames_keep_their_original_wall_time() -> None:
    row = timing_row(
        sample_index=0, video_index=0, fps=15.0, anchor=ANCHOR,
        recorded_wall_ns=int(ANCHOR["wall_unix_ns"]),
        recorded_monotonic_ns=int(ANCHOR["monotonic_ns"]),
        camera_a=_frame("A", 97_000_000_000),
        camera_b=_frame("B", 97_000_000_000),
    )
    summary = build_timing_summary([row], anchor=ANCHOR, fps=15.0)
    assert row["pair_source_offset_ms"] == -3000.0
    assert row["encoded_at_seconds"] == 0.0
    assert summary["coverage_started_at"] == "2026-09-05T04:59:57.000+00:00"


def test_timing_rows_keep_source_wall_and_encoded_positions_separate() -> None:
    row = timing_row(
        sample_index=7,
        video_index=7,
        fps=2.0,
        anchor=ANCHOR,
        recorded_wall_ns=1_788_584_401_250_000_000,
        recorded_monotonic_ns=101_250_000_000,
        camera_a=_frame("A", 101_000_000_000),
        camera_b=_frame("B", 101_020_000_000),
    )

    assert row["encoded_at_seconds"] == pytest.approx(3.5)
    assert row["pair_source_offset_ms"] == pytest.approx(1020.0)
    assert row["pair_skew_ms"] == pytest.approx(20.0)
    assert row["recorded_monotonic_offset_ms"] == pytest.approx(1250.0)
    assert row["wall_clock_error_ms"] == pytest.approx(0.0)
    assert row["pairing_quality"] == "legacy_latest"


def test_timing_rows_persist_engine_dispatch_pair_provenance() -> None:
    common = {"engine_run_id": "run-a", "dispatch_id": "run-a:42"}
    row = timing_row(
        sample_index=0,
        video_index=0,
        fps=10.0,
        anchor=ANCHOR,
        recorded_wall_ns=1_788_584_400_100_000_000,
        recorded_monotonic_ns=100_100_000_000,
        camera_a=_frame(
            "A",
            100_080_000_000,
            metadata={**common, "frame_key": "run-a:A:11"},
        ),
        camera_b=_frame(
            "B",
            100_090_000_000,
            metadata={**common, "frame_key": "run-a:B:17"},
        ),
    )

    assert row["engine_run_id"] == "run-a"
    assert row["dispatch_id"] == "run-a:42"
    assert row["pairing_quality"] == "engine_dispatch"
    assert row["cameras"]["A"]["frame_key"] == "run-a:A:11"
    assert row["cameras"]["B"]["frame_key"] == "run-a:B:17"


def test_coverage_starts_at_first_saved_source_and_exposes_real_missing_gap() -> None:
    rows = [
        {"sample_index": 0, "video_index": 0, "pair_source_offset_ms": 2000.0, "wall_clock_error_ms": 0.0},
        {"sample_index": 1, "video_index": 1, "pair_source_offset_ms": 2500.0, "wall_clock_error_ms": 0.0},
        {"sample_index": 2, "video_index": 2, "pair_source_offset_ms": 5000.0, "wall_clock_error_ms": 0.0},
    ]

    summary = build_timing_summary(rows, anchor=ANCHOR, fps=2.0)

    assert summary["coverage_started_at"] == "2026-09-05T05:00:02.000+00:00"
    assert summary["coverage_duration_seconds"] == pytest.approx(3.5)
    assert summary["coverage_intervals"] == [
        {"start_seconds": 0.0, "end_seconds": 1.0},
        {"start_seconds": 3.0, "end_seconds": 3.5},
    ]
    assert summary["coverage_gaps"] == [
        {
            "start_seconds": 1.0,
            "end_seconds": 3.0,
            "duration_seconds": 2.0,
            "reason": "missing_samples",
        }
    ]


def test_sparse_background_cadence_is_continuous_at_its_declared_rate() -> None:
    rows = [
        {"sample_index": 0, "video_index": 0, "pair_source_offset_ms": 0.0, "wall_clock_error_ms": 0.0},
        {"sample_index": 1, "video_index": 1, "pair_source_offset_ms": 500.0, "wall_clock_error_ms": 0.0},
        {"sample_index": 2, "video_index": 2, "pair_source_offset_ms": 1000.0, "wall_clock_error_ms": 0.0},
    ]

    summary = build_timing_summary(rows, anchor=ANCHOR, fps=2.0)

    assert summary["coverage_intervals"] == [{"start_seconds": 0.0, "end_seconds": 1.5}]
    assert summary["coverage_gaps"] == []


def test_wall_clock_correction_is_flagged_but_does_not_rewrite_source_time() -> None:
    rows = [
        {"sample_index": 0, "video_index": 0, "pair_source_offset_ms": 0.0, "wall_clock_error_ms": 0.0},
        {"sample_index": 1, "video_index": 1, "pair_source_offset_ms": 1000.0, "wall_clock_error_ms": -900.0},
    ]

    summary = build_timing_summary(rows, anchor=ANCHOR, fps=1.0)

    assert summary["coverage_duration_seconds"] == pytest.approx(2.0)
    assert summary["wall_clock_adjusted"] is True
    assert summary["max_wall_clock_error_ms"] == pytest.approx(900.0)


def test_wall_mapping_uses_first_saved_sample_after_pre_capture_clock_step() -> None:
    rows = [
        {"sample_index": 0, "video_index": 0, "pair_source_offset_ms": 2000.0, "wall_clock_error_ms": 1000.0},
        {"sample_index": 1, "video_index": 1, "pair_source_offset_ms": 3000.0, "wall_clock_error_ms": 1000.0},
    ]

    summary = build_timing_summary(rows, anchor=ANCHOR, fps=1.0)

    assert summary["coverage_started_at"] == "2026-09-05T05:00:03.000+00:00"
    assert summary["coverage_duration_seconds"] == pytest.approx(2.0)
    assert summary["wall_mapping_source"] == "first_saved_sample"


def test_selection_uses_source_time_and_ignores_truncated_video_tail() -> None:
    rows = [
        {
            "sample_index": 0,
            "video_index": 0,
            "encoded_at_seconds": 0.0,
            "pair_source_offset_ms": 2000.0,
            "pair_skew_ms": 5.0,
            "cameras": {"A": {"source_offset_ms": 1995.0}},
        },
        {
            "sample_index": 1,
            "video_index": 1,
            "encoded_at_seconds": 0.5,
            "pair_source_offset_ms": 2500.0,
            "pair_skew_ms": 6.0,
            "cameras": {"A": {"source_offset_ms": 2494.0}},
        },
        {
            "sample_index": 2,
            "video_index": 2,
            "encoded_at_seconds": 1.0,
            "pair_source_offset_ms": 5000.0,
            "pair_skew_ms": 7.0,
            "cameras": {"A": {"source_offset_ms": 4993.0}},
        },
    ]

    selected = TimingIndex(rows).select(
        requested_at_seconds=3.0,
        slot="A",
        frame_count=2,
    )

    assert selected is not None
    assert selected.sample_index == 1
    assert selected.video_index == 1
    assert selected.at_seconds == pytest.approx(0.5)
    assert selected.camera_at_seconds == pytest.approx(0.494)
    assert selected.encoded_at_seconds == pytest.approx(0.5)


def test_index_preserves_duplicate_samples_clock_order_and_seek_ties() -> None:
    index = TimingIndex([
        {"sample_index": sample, "video_index": video, "pair_source_offset_ms": offset}
        for video, (sample, offset) in enumerate([
            (0, 2000), (8, 5000), (8, 2500), (3, 4000),
            (4, None), (4, 6000), (6, 1500),
        ])
    ])
    assert index.sample_time_seconds(8) == 3.0
    assert index.sample_time_seconds(4) is None
    assert index.sample_time_seconds(6) == 0.0
    assert index.sample_time_seconds(99) is None
    selected = index.select(requested_at_seconds=2.5, slot="A")
    assert selected is not None and selected.video_index == 1
    selected = index.select(requested_at_seconds=0.5, slot="B")
    assert selected is not None and selected.video_index == 2
    selected = index.select(requested_at_seconds=3, slot="A", frame_count=1)
    assert selected is not None and selected.video_index == 0
    incomplete = TimingIndex([{"sample_index": 0}])
    assert incomplete.sample_time_seconds(0) is None
    assert incomplete.select(requested_at_seconds=0, slot="A") is None
