from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.review.recordings import (
    _cached_safe_plan,
    metadata_inspect,
    plan_from_safe_samples,
    plan_from_samples,
)


def _track(track_id: int) -> dict[str, object]:
    return {
        "track_id": track_id,
        "bbox": [20, 10, 50, 95],
        "confidence": 0.9,
        "timestamp_ms": 1_000.0,
        "pose_keypoints": [[25, 20, 0.9], [30, 30, 0.8], [35, 40, 0.8]],
    }


def _row(
    index: int,
    *,
    a_tracks: list[dict[str, object]] | None = None,
    b_tracks: list[dict[str, object]] | None = None,
    a_available: bool = True,
    b_available: bool = True,
) -> dict[str, object]:
    def camera(available: bool, luma: float) -> dict[str, object]:
        return {
            "recording_available": available,
            "detector_signal": {
                "usable": available,
                "luma": luma,
                "luma_percentile": 95,
                "reject_below": 36.0,
                "resume_above": 44.0,
                "consecutive_frames": 3,
            },
        }

    return {
        "sample_index": index,
        "recorded_at_monotonic_ns": 10_000_000_000 + index * 100_000_000,
        "capture_skew_ms": 2.0,
        "A": camera(a_available, 28.0 if not a_available else 70.0),
        "B": camera(b_available, 80.0),
        "tracks": {
            "A": {"frame_size": [100, 100], "tracks": list(a_tracks or [])},
            "B": {"frame_size": [100, 100], "tracks": list(b_tracks or [])},
        },
    }


def _write_samples(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_video(path: Path, *, frames: int = 12, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (100, 100))
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = np.full((100, 100, 3), 20 + index, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_blackout_breaks_lifecycle_without_creating_transfer_cue(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    rows = [
        _row(0, a_tracks=[_track(11)]),
        _row(1, a_tracks=[_track(11)]),
        _row(2, b_tracks=[_track(22)], a_available=False),
        _row(3, b_tracks=[_track(22)], a_available=False),
        _row(4, a_tracks=[_track(33)], b_tracks=[_track(22)]),
        _row(5, a_tracks=[_track(33)], b_tracks=[_track(22)]),
    ]
    _write_samples(samples, rows)

    plan = plan_from_safe_samples(samples, media_fps=10.0, timeline_bin_seconds=0.1)

    reasons = [reason for window in plan["windows"] for reason in window.get("reasons", [])]
    assert not any(reason.startswith("safe_transfer_like:") for reason in reasons)
    assert plan["summary"]["evidence_unavailable_samples"] == {"A": 2, "B": 0}
    assert plan["summary"]["evidence_unavailable_fraction"] == {"A": 0.333333, "B": 0.0}


def test_unavailable_sample_disqualifies_hard_negative_candidate(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    rows = [
        _row(index, b_tracks=[_track(22)], a_available=index != 4)
        for index in range(10)
    ]
    _write_samples(samples, rows)

    plan = plan_from_safe_samples(samples, media_fps=10.0, timeline_bin_seconds=1.0)

    assert plan["contrast_candidates"] == []
    timeline = plan["timeline"][0]
    assert timeline["A_evidence_unavailable_samples"] == 1
    assert timeline["A_recording_unavailable_samples"] == 1
    assert timeline["A_signal_unusable_samples"] == 1
    assert timeline["A_luma_min"] == 28.0
    assert timeline["A_luma_max"] == 70.0


def test_metadata_inspect_marks_unavailable_tracks_untrusted(tmp_path: Path) -> None:
    session = tmp_path / "20261002_010203_abcd1234"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4")
    (session / "manifest.json").write_text(
        json.dumps({"session_id": session.name, "target_fps": 10.0}),
        encoding="utf-8",
    )
    samples = session / "samples.jsonl"
    _write_samples(
        samples,
        [
            _row(0, a_tracks=[_track(11)]),
            _row(1, a_tracks=[_track(11)], a_available=False),
            _row(2, a_tracks=[_track(12)]),
        ],
    )

    result = metadata_inspect(
        session,
        mode="blind",
        start_seconds=0.0,
        end_seconds=0.3,
        timeline_bin_seconds=0.1,
    )

    unavailable = result["raw_samples"][1]["cameras"]["A"]
    assert unavailable["recording_available"] is False
    assert unavailable["evidence_available"] is False
    assert unavailable["tracks"] == []
    assert unavailable["ignored_track_count"] == 1
    assert unavailable["detector_signal"] == {
        "usable": False,
        "luma": 28.0,
        "luma_percentile": 95,
        "reject_below": 36.0,
        "resume_above": 44.0,
        "consecutive_frames": 3,
    }


def test_discovery_plan_does_not_turn_blackout_into_track_changes(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    _write_samples(
        samples,
        [
            _row(0, a_tracks=[_track(11)]),
            _row(1, a_tracks=[_track(11)]),
            _row(2, a_tracks=[_track(11)], a_available=False),
            _row(3, a_tracks=[_track(12)]),
            _row(4, a_tracks=[_track(12)]),
        ],
    )

    plan = plan_from_samples(samples, signals=("track", "pose"), media_fps=10.0)

    reasons = [reason for window in plan["windows"] for reason in window.get("reasons", [])]
    assert reasons.count("track:A:change") == 1  # initial appearance only
    assert reasons.count("pose:A:appeared") == 1
    assert "pose:A:ended" not in reasons


def test_safe_plan_cache_invalidates_pre_availability_contract(tmp_path: Path) -> None:
    session = tmp_path / "20261002_010203_abcd1234"
    session.mkdir()
    samples = session / "samples.jsonl"
    _write_samples(samples, [_row(0), _row(1)])
    cache_root = tmp_path / "review_cache"
    cache_root.mkdir()
    stat = samples.stat()
    cache_path = cache_root / f"{session.name}.safe-plan.json"
    cache_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "input_signature": {
                    "path": str(samples.resolve()),
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                },
                "parameters": {
                    "review_version": 11,
                    "media_fps": 10.0,
                    "max_windows": 6,
                    "max_contrast_windows": 2,
                },
                "plan": {"stale": True},
            }
        ),
        encoding="utf-8",
    )

    plan, cache_hit = _cached_safe_plan(
        session,
        samples,
        media_fps=10.0,
        cache_root=cache_root,
    )

    assert cache_hit is False
    assert "stale" not in plan
    rewritten = json.loads(cache_path.read_text(encoding="utf-8"))
    assert rewritten["parameters"]["availability_contract"] == 2


def _buffered_row(index: int, *, capture_ms: int | None = None, **kwargs):
    row = _row(index, **kwargs)
    # Eight seconds of lookback are encoded in a burst, 5ms apart.
    row["recorded_at_monotonic_ns"] = 18_000_000_000 + index * 5_000_000
    source = 10_000_000_000 + (index * 100 if capture_ms is None else capture_ms) * 1_000_000
    row["A"]["captured_at_ns"] = source - 4_000_000
    row["B"]["captured_at_ns"] = source
    return row


def test_buffered_metadata_inspects_the_selected_video_frames(tmp_path: Path) -> None:
    for camera in "ab":
        _write_video(tmp_path / f"camera_{camera}.mp4")
    (tmp_path / "manifest.json").write_text('{"target_fps":10.0}', encoding="utf-8")
    rows = [_buffered_row(i, capture_ms=i * 120) for i in range(12)]
    _write_samples(tmp_path / "samples.jsonl", rows)
    report = metadata_inspect(tmp_path, mode="blind", start_seconds=0.3, end_seconds=0.5)
    selected = report["raw_samples"]
    assert [s["sample_index"] for s in selected] == [3, 4, 5]
    assert [s["time_seconds"] for s in selected] == [0.3, 0.4, 0.5]
    assert [s["source_time_seconds"] for s in selected] == [0.36, 0.48, 0.6]


def test_buffered_event_is_projected_from_capture_time_to_playback(tmp_path: Path) -> None:
    rows = [_buffered_row(i, capture_ms=i * 120) for i in range(30)]
    rows[20]["tracks"]["passage"] = {"events": [{
        "event_id": "diagnostic", "timestamp_ms": 11_200, "status": "confirmed",
    }]}
    samples = tmp_path / "samples.jsonl"
    _write_samples(samples, rows)
    plan = plan_from_samples(samples, signals=("event",), media_fps=10, context_seconds=0.2)
    assert len(plan["windows"]) == 1
    window = plan["windows"][0]
    assert (window["start_seconds"], window["end_seconds"]) == (0.8, 1.2)
    assert plan_from_safe_samples(samples)["summary"]["duration_seconds"] == 3.48


def test_sustained_contact_does_not_keep_triggering_on_an_empty_doorway(tmp_path: Path) -> None:
    near = dict(_track(1), bbox=[20, 10, 50, 99])
    samples = tmp_path / "samples.jsonl"
    _write_samples(samples, [
        _row(i, a_tracks=[near] if i < 4 else [], b_tracks=[near] if i < 4 else [])
        for i in range(100)
    ])
    plan = plan_from_safe_samples(samples, media_fps=10.0)
    hints = [hint["time_seconds"] for window in plan["windows"] for hint in window["cue_hints"]
             if hint["reason"] == "safe_bottom_proximity:both"]
    assert hints == [0.1]


def test_contact_and_transfer_cannot_jump_a_hidden_capture_gap(tmp_path: Path) -> None:
    near = dict(_track(1), bbox=[20, 10, 50, 99])
    rows = [
        _buffered_row(i, capture_ms=i * 100 + (4000 if i >= 4 else 0),
                      a_tracks=[near] if i < 3 else [], b_tracks=[near] if i >= 4 else [])
        for i in range(10)
    ]
    samples = tmp_path / "samples.jsonl"
    _write_samples(samples, rows)
    plan = plan_from_safe_samples(samples, media_fps=10.0)
    reasons = {r for w in plan["windows"] for r in w["reasons"]}
    assert "safe_bottom_proximity:both" not in reasons
    assert not any(reason.startswith("safe_transfer_like:") for reason in reasons)


def test_new_contact_pairs_with_person_still_at_door_not_just_their_first_frame(tmp_path: Path) -> None:
    near = dict(_track(1), bbox=[20, 10, 50, 99])
    samples = tmp_path / "samples.jsonl"
    _write_samples(samples, [
        _buffered_row(i, a_tracks=[near], b_tracks=[near] if i >= 36 else [])
        for i in range(42)
    ])
    plan = plan_from_safe_samples(samples, media_fps=10)
    assert [hint["time_seconds"] for win in plan["windows"] for hint in win["cue_hints"]
            if hint["reason"] == "safe_bottom_proximity:both"] == [3.7]


def test_short_unavailable_bins_split_contrast_review_windows(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    _write_samples(samples, [_row(i, b_tracks=[_track(8)], a_available=i != 8) for i in range(24)])
    plan = plan_from_safe_samples(samples, media_fps=10.0, timeline_bin_seconds=0.1)
    candidates = plan["contrast_candidates"]
    assert candidates
    assert all(w["end_seconds"] <= 0.8 or w["start_seconds"] >= 0.9 for w in candidates)


def test_missing_capture_time_breaks_run_before_lifecycle_changes(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    near = dict(_track(3), bbox=[20, 10, 50, 99])
    _write_samples(samples, [
        _buffered_row(i, capture_ms=i * 100 + (2000 if i >= 3 else 0),
                      a_tracks=[near] if i < 3 else [], b_tracks=[near] if i >= 3 else [])
        for i in range(8)
    ])
    plan = plan_from_safe_samples(samples, media_fps=10.0)
    assert not any(r.startswith("safe_transfer_like:") for w in plan["windows"] for r in w["reasons"])
    assert plan["summary"]["source_discontinuities"] == 1
    assert not plan["contrast_candidates"]


def test_missing_clock_rows_cannot_bridge_a_transfer_in_either_mode(tmp_path: Path) -> None:
    rows = [
        _buffered_row(i, a_tracks=[_track(8)] if i < 3 else [], b_tracks=[_track(7)] if i >= 4 else [])
        for i in range(8)
    ]
    for side in "AB":
        del rows[3][side]["captured_at_ns"]
    samples = tmp_path / "samples.jsonl"
    _write_samples(samples, rows)
    safe = plan_from_safe_samples(samples, media_fps=10.0)
    assert safe["summary"]["source_discontinuities"] == 1
    assert not any(r.startswith("safe_transfer_like:") for w in safe["windows"] for r in w["reasons"])
    discovery = plan_from_samples(samples, media_fps=10.0, signals=("pose",))
    assert [r for w in discovery["windows"] for r in w["reasons"]] == ["pose:A:appeared"]


def test_discovery_reads_compact_last_event_without_double_counting(tmp_path: Path) -> None:
    rows = [_buffered_row(i) for i in range(12)]
    event = {"event_id": "single", "timestamp_ms": 10_400, "status": "confirmed"}
    rows[6]["tracks"]["passage"] = {"last_event": event}
    rows[7]["tracks"]["passage"] = {"events": [], "last_event": event}
    samples = tmp_path / "samples.jsonl"
    _write_samples(samples, rows)
    plan = plan_from_samples(samples, signals=("event",), media_fps=10, context_seconds=0.1)
    assert plan["summary"]["cue_count"] == 1
    assert plan["windows"][0]["start_seconds"] == 0.3


def test_unconfirmed_audit_is_aggregate_only_and_keeps_unknowns(tmp_path: Path) -> None:
    from pipeline.passage.review.recordings import unconfirmed_activity

    def clip(name: str, *, legacy=False, status=None, edge=False, missing=False, blackout=False, at=3.2):
        directory = tmp_path / f"20261212_{name}"
        directory.mkdir()
        events = [
            {"event_id": "private-event", "at_seconds": at},
            {"event_id": "private-rejected", "at_seconds": 1.0, "status": "expired"},
        ]
        if status is not None:
            events[0]["status"] = status
        metadata = {
            "state": "complete", "paired_samples": 61, "target_fps": 10, "duration_seconds": 0.3,
            "timing": {"sample_count": 61, "quality": "source_indexed", "coverage_duration_seconds": 6.1},
            "cameras": {"A": {"role": "inside"}, "B": {"role": "outside"}},
            "review_summary": {
                "has_people": True, "known_labels": ["private-label"], "known_count": 1,
                "passage_events": events,
                "cameras": {k: {"has_bottom_contact": True, "samples_with_people": 10} for k in "AB"},
            },
        }
        if legacy:
            metadata["metadata"] = {"passage": {"mode": "dual_passage"}}
        if name == "gap":
            metadata["timing"]["coverage_intervals"] = [
                {"start_seconds": 0, "end_seconds": 3.2}, {"start_seconds": 3.4, "end_seconds": 6.1},
            ]
        (directory / "manifest.json").write_text(json.dumps(metadata))
        _write_samples(directory / "timing.jsonl", [
            {"sample_index": i, "video_index": i, "pair_source_offset_ms": i * 100,
             "recorded_monotonic_offset_ms": i * 5,
             "cameras": {k: {"frame_key": str(i), "source_offset_ms": i * 100} for k in "AB"}}
            for i in range(61)
        ])
        if not missing:
            near = dict(_track(4), bbox=[10, 10, 55, 99])
            switch = 5 if edge else 30
            _write_samples(directory / "samples.jsonl", [
                _buffered_row(i, a_tracks=[near] if i < switch else [],
                              b_tracks=[near] if i >= switch else [], a_available=not (blackout and i == 15))
                for i in range(61)
            ])

    clip("inside")
    clip("edge", edge=True)
    clip("blackout", blackout=True)
    clip("missing", missing=True)
    clip("confirmed", status="confirmed", missing=True)
    clip("implicit", legacy=True, missing=True)
    clip("before", legacy=True, at=-.44)
    clip("after", legacy=True, at=6.1)
    clip("gap", legacy=True, status=" ", at=3.2)
    before = sorted(tmp_path.rglob("*"))
    report = unconfirmed_activity(tmp_path, date="2026-12-12")
    assert sorted(tmp_path.rglob("*")) == before
    assert report["paired_clips_with_usable_cadence"] == 9
    assert report["clips_with_saved_confirmation"] == report["saved_confirmations"] == 2
    assert report["neighbor_confirmations_outside_capture"] == 2
    assert report["day_confirmation_sequence"]["absent_between_saved_numbers"] is None
    assert report["confirmations_inside_capture_gaps"] == 1
    assert report["clips_without_saved_confirmation"] == 7
    assert report["unconfirmed_by_review_hint"] == {
        "interior_transfer": 4, "edge_transfer": 1, "unreadable_samples": 1, "evidence_gap": 1,
    }
    assert "private-" not in json.dumps(report) and "20261212_" not in json.dumps(report)


def test_confirmation_gaps_use_all_retained_summaries_but_never_join_runs_or_days(tmp_path: Path) -> None:
    from pipeline.passage.review.recordings import unconfirmed_activity

    def save(directory, run, numbers, *, shadow=False):
        path = tmp_path / directory
        path.mkdir()
        manifest = {
            "state": "complete",
            "metadata": {"engine_run_id": run, "passage": {"run_id": run, "mode": "dual_passage", "shadow": shadow}},
            "review_summary": {"passage_events": [
                {"event_id": f"{run}:{n}", "status": "" if n == 8 else "confirmed", "at_seconds": .1}
                for n in numbers
            ] + [
                {"event_id": f"{run}:9", "status": "ambiguous", "at_seconds": .3},
                {"event_id": "other:100", "status": "confirmed", "at_seconds": .3},
            ]},
        }
        (path / "manifest.json").write_text(json.dumps(manifest))

    save("20261212_01", "private-first", [7, 8])
    save("20261212_02", "private-first", [8, 11, "not-a-counter"])
    save("20261212_03", "private-second", [85])
    save("20261212_04", "private-first", [10], shadow=True)
    save("20261213_01", "private-second", [90])
    report = unconfirmed_activity(tmp_path, date="2026-12-12")
    assert report["day_confirmation_sequence"] == {
        "distinct_numbered_confirmations": 4, "runs_with_two_or_more": 1, "absent_between_saved_numbers": 2,
    }
    assert "private-" not in json.dumps(report)
