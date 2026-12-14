from __future__ import annotations

import gzip
import json
from copy import deepcopy

import pytest

from pipeline.passage.scene_crossing import DECISION_DELAY_MS
from pipeline.passage.benchmark.installed_evaluation import (
    _combined_recorded_runtime_tape,
    _extend_bounded_history,
    _legacy_master_aligned_rows,
    _require_complete_source_trace,
    _require_replay_report_binding,
    _score_settled_events,
    _scene_crossing_score_diagnostics,
    _scene_crossing_support_diagnostics,
)
from pipeline.passage.training.runtime_tape import SettledEvent


def _truth() -> dict:
    return {
        "source_videos": {
            "inside": {"frames": 1125, "fps": 30.0},
            "outside": {"frames": 1141, "fps": 30.0},
        },
        "events": [
            {"event_id": "exit-1", "direction": "exit", "start_seconds": 2.0, "end_seconds": 2.4},
        ],
        "hard_negative_intervals": [
            {"start_seconds": 4.0, "end_seconds": 5.0, "description": "retreat"},
        ],
    }


@pytest.mark.parametrize("advance_period_ms", [None, 100.0])
def test_batched_replay_preserves_causal_scores_lifecycle_and_flush(monkeypatch, advance_period_ms) -> None:
    import torch
    from pipeline.passage import scene_crossing as live
    from pipeline.passage.benchmark.installed_evaluation import _replay_batched_scene
    from pipeline.passage.training.runtime_replay import replay_runtime_tape
    from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape, TrackBoundary

    torch.manual_seed(813)
    model = live.SceneCrossingDirectionalModel().eval()
    metadata = {"checkpoint_version": live.CHECKPOINT_VERSION,
                "thresholds": [[0.1, 0.1], [0.1, 0.1]], "architecture": {"peak_prominence": 0.0}}
    monkeypatch.setattr(live, "load_scene_crossing_checkpoint", lambda _path: (deepcopy(model), metadata, "test"))
    observations, samples, boundaries = [], [], []
    for index in range(65):
        for slot, role in (("A", "inside"), ("B", "outside")):
            if slot == "B" and index % 9 == 0:
                continue
            timestamp = 1000.0 + index * 70 + (200 if index >= 30 else 0) + (15 if slot == "B" else 0)
            samples.append(CameraSample(slot, role, timestamp, index))
            present = index < 21 if slot == "A" else 22 <= index < 45
            if present:
                observations.append({"slot_id": slot, "camera_role": role, "local_track_id": 1,
                    "frame_index": index, "timestamp_ms": timestamp, "frame_size": [640, 360],
                    "bbox": [100 + index * 3, 30, 300 + index * 3, 350], "detection_confidence": 0.9})
            if index == (21 if slot == "A" else 46):
                boundaries.append(TrackBoundary(slot, role, 1, "retired", timestamp, index))
    tape = RuntimeTape(tuple(observations), tuple(boundaries), camera_samples=tuple(samples))
    results, traces = [], []
    for replay in (replay_runtime_tape, _replay_batched_scene):
        runtime = live.SceneCrossingRuntime(checkpoint_path="unused.pt", run_id="parity")
        trace = {}
        def collect(_timestamp, snapshot):
            if snapshot["latest_scores"] is not None:
                trace[snapshot["sample_total"]] = snapshot["latest_scores"]
        result = replay(runtime, tape, on_advance=collect, advance_period_ms=advance_period_ms)
        result.pop("inference_seconds")
        results.append(result); traces.append(trace)
    assert results[0]["recent_support_edges"]
    assert traces[0].keys() == traces[1].keys()
    for index in traces[0]:
        assert traces[0][index] == pytest.approx(traces[1][index], abs=2e-6)
    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                if key.endswith("probability") or key == "confidence":
                    assert a[key] == pytest.approx(b[key], abs=2e-6)
                else:
                    compare(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b)
            for left, right in zip(a, b, strict=True):
                compare(left, right)
        else:
            assert a == b
    compare(results[0], results[1])


def test_settled_event_scoring_keeps_unreviewed_events_out_of_precision() -> None:
    truth = _truth()
    events = [
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=2500.0,
            evidence_ids=("a", "b"),
            evidence_timestamps_ms=(2200.0, 2300.0),
            settlement="paired",
        ),
        SettledEvent(
            stream_id="session",
            direction="entry",
            emitted_at_ms=4800.0,
            evidence_ids=("c",),
            evidence_timestamps_ms=(4500.0,),
            settlement="single",
        ),
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=7500.0,
            evidence_ids=("d",),
            evidence_timestamps_ms=(7000.0,),
            settlement="single",
        ),
    ]

    metrics = _score_settled_events(events, truth)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["unlabelled_emitted_events"] == 1
    assert metrics["precision_on_reviewed_event_coverage"] == 0.5


def test_settled_event_scoring_allows_one_review_frame_at_positive_edges() -> None:
    truth = _truth()
    event = SettledEvent(
        stream_id="session",
        direction="exit",
        emitted_at_ms=2050.0,
        evidence_ids=("a",),
        evidence_timestamps_ms=(1980.0,),
        settlement="single",
    )

    metrics = _score_settled_events([event], truth)

    assert metrics["tp"] == 1
    assert metrics["fn"] == 0
    assert metrics["review_edge_tolerance_ms"] == 33.333333


def test_settled_event_scoring_counts_duplicate_and_wrong_direction() -> None:
    truth = _truth()
    events = [
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=2500.0,
            evidence_ids=("a",),
            evidence_timestamps_ms=(2200.0,),
            settlement="single",
        ),
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=2600.0,
            evidence_ids=("b",),
            evidence_timestamps_ms=(2300.0,),
            settlement="single",
        ),
        SettledEvent(
            stream_id="session",
            direction="entry",
            emitted_at_ms=2550.0,
            evidence_ids=("c",),
            evidence_timestamps_ms=(2250.0,),
            settlement="single",
        ),
    ]

    metrics = _score_settled_events(events, truth)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 2
    assert metrics["duplicates"] == 1
    assert metrics["wrong_direction"] == 1
    assert metrics["fn"] == 0


@pytest.mark.parametrize("predictions, expected", [(1, (1, 0, 1)), (2, (2, 0, 0)), (3, (2, 1, 0))])
def test_overlapping_crossings_match_one_to_one(predictions: int, expected: tuple) -> None:
    truth = _truth()
    truth["events"].append({**truth["events"][0], "event_id": "exit-2"})
    events = [SettledEvent(stream_id="session", direction="exit", emitted_at_ms=2500 + index * 50,
                          evidence_ids=(str(index),), evidence_timestamps_ms=(2200 + index * 25,), settlement="paired")
              for index in range(predictions)]
    result = _score_settled_events(events, truth)
    assert (result["tp"], result["fp"], result["fn"]) == expected
    assert result["ambiguous_emitted_events"] == 0
    matched = [row["matched_truth_event_id"] for row in result["events"] if row["outcome"] == "tp"]
    assert len(matched) == len(set(matched))


def test_overlapping_matching_preserves_events_with_only_one_possible_truth() -> None:
    truth = _truth()
    truth["events"].append({"event_id": "exit-2", "direction": "exit", "start_seconds": 2.2, "end_seconds": 2.8})
    events = [SettledEvent(stream_id="session", direction="exit", emitted_at_ms=at + 700,
                          evidence_ids=(str(at),), evidence_timestamps_ms=(at,), settlement="paired") for at in (2210, 2010)]
    result = _score_settled_events(events, truth)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0)
    assert result["events"][1]["matched_truth_event_id"] == "exit-1"


def test_unavailable_inside_frames_keep_the_review_clock_but_not_their_tracks(tmp_path) -> None:
    truth = {
        "source_videos": {role: {"frames": 4, "fps": 10.} for role in ("inside", "outside")},
        "events": [{"start_seconds": .2, "end_seconds": .3}],
        "reviewed_intervals": [{"start_seconds": .3, "end_seconds": .4}],
        "hard_negative_intervals": [{"start_seconds": .1, "end_seconds": .2}],
    }
    for slot in ("A", "B"):
        with gzip.open(tmp_path / f"camera_{slot}.samples.jsonl.gz", "wt") as f:
            for i, ms in enumerate((0, 90, 220, 600)):
                row = {
                    slot: {"frame_index": i, "captured_at_ns": ms * 1_000_000,
                           "recording_available": not (slot == "A" and i == 1)},
                    "tracks": {slot: {"frame_size": [640, 360], "tracks": []}},
                }
                print(json.dumps(row), file=f)
    tape, _, aligned = _combined_recorded_runtime_tape(
        trace_dir=tmp_path, truth=truth, normalize_legacy_to_master=False, use_recorded_clock=True,
    )
    assert [s.frame_index for s in tape.camera_samples if s.slot_id == "A"] == [0, 2, 3]
    assert aligned["events"] == [{"start_seconds": .22, "end_seconds": .6}]
    assert aligned["reviewed_intervals"] == [{"start_seconds": .6, "end_seconds": .7}]
    assert aligned["hard_negative_intervals"] == [{"start_seconds": .09, "end_seconds": .22}]
    assert truth["events"][0]["start_seconds"] == .2


def test_legacy_joint_trace_resamples_source_frames_onto_master_clock() -> None:
    truth = {
        "source_videos": {
            "inside": {"frames": 3, "fps": 1.0},
            "outside": {"frames": 5, "fps": 1.0},
        },
        "timebase": {"mode": "legacy_normalized_position"},
    }
    rows = []
    for index in range(5):
        rows.append(
            {
                "sample_index": index,
                "recorded_at_monotonic_ns": index * 1_000_000_000,
                "source_marker": index,
                "B": {
                    "frame_index": index,
                    "captured_at_ns": index * 1_000_000_000,
                },
                "tracks": {
                    "B": {
                        "frame_index": index,
                        "tracks": [
                            {
                                "track_id": 7,
                                "frame_index": index,
                                "timestamp_ms": index * 1_000.0,
                            }
                        ],
                    }
                },
            }
        )

    aligned = _legacy_master_aligned_rows(
        rows,
        slot_id="B",
        role="outside",
        truth=truth,
    )

    assert [row["source_marker"] for row in aligned] == [0, 2, 4]
    assert [row["sample_index"] for row in aligned] == [0, 1, 2]
    assert [row["B"]["frame_index"] for row in aligned] == [0, 1, 2]
    assert [row["tracks"]["B"]["frame_index"] for row in aligned] == [0, 1, 2]
    assert [row["tracks"]["B"]["tracks"][0]["timestamp_ms"] for row in aligned] == [
        0.0,
        1_000.0,
        2_000.0,
    ]


def test_source_bound_trace_rejects_interrupted_replay(tmp_path) -> None:
    truth = {
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0},
            "outside": {"frames": 3, "fps": 15.0},
        }
    }
    rows = [
        {"sample_index": 0, "A": {"frame_index": 0}},
        {"sample_index": 1, "A": {"frame_index": 1}},
    ]

    with pytest.raises(ValueError, match="replay trace is incomplete"):
        _require_complete_source_trace(
            rows,
            truth=truth,
            slot_id="A",
            role="inside",
            trace_path=tmp_path / "camera_A.samples.jsonl.gz",
        )


def test_source_bound_trace_rejects_noncontiguous_frames(tmp_path) -> None:
    truth = {
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0},
            "outside": {"frames": 3, "fps": 15.0},
        }
    }
    rows = [
        {"sample_index": 0, "A": {"frame_index": 0}},
        {"sample_index": 1, "A": {"frame_index": 2}},
        {"sample_index": 2, "A": {"frame_index": 2}},
    ]

    with pytest.raises(ValueError, match="replay trace is not contiguous"):
        _require_complete_source_trace(
            rows,
            truth=truth,
            slot_id="A",
            role="inside",
            trace_path=tmp_path / "camera_A.samples.jsonl.gz",
        )


def test_replay_receipt_binds_frozen_source_hashes(tmp_path) -> None:
    truth = {
        "session_id": "session-1",
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "inside-sha"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
    }
    report = {
        "session_id": "session-1",
        "sources": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "inside-sha"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
        "cameras": {
            "A": {"source_frames": 3, "trace_file": "camera_A.samples.jsonl.gz"},
            "B": {"source_frames": 3, "trace_file": "camera_B.samples.jsonl.gz"},
        },
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    binding = _require_replay_report_binding(trace_dir=tmp_path, truth=truth)

    assert binding["path"] == str(report_path)
    assert len(binding["sha256"]) == 64


def test_replay_receipt_rejects_source_hash_mismatch(tmp_path) -> None:
    truth = {
        "session_id": "session-1",
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "inside-sha"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
    }
    report = {
        "session_id": "session-1",
        "sources": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "wrong"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
        "cameras": {
            "A": {"source_frames": 3, "trace_file": "camera_A.samples.jsonl.gz"},
            "B": {"source_frames": 3, "trace_file": "camera_B.samples.jsonl.gz"},
        },
    }
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="source hash mismatch"):
        _require_replay_report_binding(trace_dir=tmp_path, truth=truth)


def test_scene_crossing_score_diagnostics_aligns_scores_to_evidence_delay() -> None:
    truth = _truth()
    scores = [
        {
            "timestamp_ms": 2_000.0 + DECISION_DELAY_MS,
            "entry_probability": 0.1,
            "exit_probability": 0.8,
            "entry_overflow_probability": 0.3,
            "exit_overflow_probability": 0.4,
            "inside_people": 1,
            "outside_people": 0,
        },
        {
            "timestamp_ms": 2_300.0 + DECISION_DELAY_MS,
            "entry_probability": 0.2,
            "exit_probability": 0.6,
            "entry_overflow_probability": 0.1,
            "exit_overflow_probability": 0.7,
            "inside_people": 0,
            "outside_people": 1,
        },
    ]

    diagnostics = _scene_crossing_score_diagnostics(
        scores,
        truth=truth,
        thresholds=((0.55, 0.35), (0.75, 0.65)),
    )

    peak = diagnostics["truth_events"][0]["peak"]
    assert peak["probability"] == 0.8
    assert peak["threshold"] == 0.35
    assert peak["evidence_timestamp_ms"] == 2_000.0
    assert peak["inside_people"] == 1
    assert peak["overflow_peak"]["probability"] == 0.7
    assert peak["overflow_peak"]["threshold"] == 0.65
    assert peak["overflow_peak"]["evidence_timestamp_ms"] == 2_300.0


def test_extend_bounded_history_recovers_rows_across_rollover() -> None:
    output = [{"edge_id": 0}]
    previous = [{"edge_id": 1}, {"edge_id": 2}, {"edge_id": 3}]
    current = [{"edge_id": 2}, {"edge_id": 3}, {"edge_id": 4}, {"edge_id": 5}]

    _extend_bounded_history(output, previous, current)

    assert output == [{"edge_id": 0}, {"edge_id": 4}, {"edge_id": 5}]


def test_scene_crossing_support_diagnostics_keeps_miss_causal_window() -> None:
    score_diagnostics = {
        "truth_events": [
            {
                "event_id": "entry-miss",
                "direction": "entry",
                "peak": {
                    "evidence_timestamp_ms": 2_000.0,
                    "probability": 0.8,
                    "threshold": 0.45,
                },
            },
            {
                "event_id": "exit-hit",
                "direction": "exit",
                "peak": {
                    "evidence_timestamp_ms": 8_000.0,
                    "probability": 0.9,
                    "threshold": 0.45,
                },
            },
        ]
    }
    decisions = [
        {
            "direction": "entry",
            "evidence_timestamp_ms": 1_950.0,
            "status": "deferred",
        },
        {
            "direction": "entry",
            "evidence_timestamp_ms": 500.0,
            "status": "confirmed",
        },
    ]
    edges = [
        {"role": "outside", "kind": "departure", "timestamp_ms": 1_700.0},
        {"role": "inside", "kind": "arrival", "timestamp_ms": 2_200.0},
        {"role": "outside", "kind": "arrival", "timestamp_ms": 2_100.0},
    ]

    diagnostics = _scene_crossing_support_diagnostics(
        decisions,
        edges,
        score_diagnostics=score_diagnostics,
        missed_truth_event_ids=["entry-miss"],
    )

    assert len(diagnostics["truth_events"]) == 1
    row = diagnostics["truth_events"][0]
    assert row["event_id"] == "entry-miss"
    assert row["matching_decisions"] == [decisions[0]]
    assert row["competing_decisions"] == [decisions[1]]
    assert row["source_departures"] == [edges[0]]
    assert row["destination_arrivals"] == [edges[1]]
