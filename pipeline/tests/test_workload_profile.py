from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "validation" / "run_workload_profile.py"
SPEC = importlib.util.spec_from_file_location("workload_profile", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
PROFILE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


def test_profiler_invokes_the_canonical_replay_adapter() -> None:
    assert PROFILE.BENCHMARK == MODULE_PATH.with_name("run_production_replay.py")
    assert PROFILE.BENCHMARK.is_file()


def test_profiler_aggregates_label_redacted_continuity_replay_evidence() -> None:
    records = [
        {
            "workload": "one",
            "effective_face_path": "pose",
            "gpu_profile_actual": "turbo",
            "run_index": 1,
            "report": {
                "input_videos": [{"sha256": "a"}, {"sha256": "b"}],
                "model_batch_contract": {"adapter": "offline-replay"},
                "continuity_rescue_evidence": {
                    "tracker_lineage": "current_production_tracker",
                    "coverage": {
                        "state": "later_face_proven_candidate_events",
                        "track_observations": 12,
                        "unique_track_count": 3,
                        "accepted_face_truth_observations": 4,
                        "accepted_face_truth_track_count": 2,
                    },
                    "summary": {
                        "candidate_events": 2,
                        "later_face_proven_events": 1,
                        "same_person": 1,
                        "different_person": 0,
                        "cpu_abstentions": 1,
                        "cpu_wrong_links": 0,
                        "promotion_eligible_residuals": 1,
                        "hard_negatives": 0,
                    },
                    "events": [{"candidate_track_id": 7, "candidate_identity_token": "identity_001"}],
                },
            },
        }
    ]

    result = PROFILE._continuity_rescue_evidence(records)

    assert result["run_count"] == 1
    assert result["missing_run_count"] == 0
    assert result["decision_support"] == "coverage_diagnostic_only"
    assert result["promotion_gate_source"] == "live_continuity_harvest"
    assert result["coverage"]["truth_covered_run_count"] == 1
    assert result["coverage"]["insufficient_truth_run_count"] == 0
    assert result["coverage"]["track_observations"] == 12
    assert result["runs"][0]["coverage"]["state"] == "later_face_proven_candidate_events"
    assert "Archive replay is diagnostic only" in result["coverage"]["interpretation"]
    assert result["summary"]["promotion_eligible_residuals"] == 1
    assert result["runs"][0]["input_videos"][0]["sha256"] == "a"
    assert "Alice" not in json.dumps(result)


def test_scrfd_profile_uses_deferred_face_search_for_pad_contract(tmp_path: Path) -> None:
    class Args:
        config = tmp_path / "config.json"
        registry = tmp_path / "registry.json"
        sample_fps = 0.0
        warmup_pairs = 15
        max_pairs = 600
        cpu_max_khz = 1_497_600
        deferred_recognition_batch_size = 2
        face_scan_hz = 10.0
        face_scan_max_edge = 224
        profile = False
        telemetry_interval = 0.05
        tegrastats = False
        gpu_profiles = ["turbo"]
        performance_lease = True
        target_label = None
        tracker_config = None
        calibration_json = None
        pose_max_nose_offset_ratio = None
        pose_max_calibration_disagreement_ratio = None
        topdown_pose = None

    command = PROFILE._replay_command(
        args=Args(),
        workload={
            "video_a": tmp_path / "a.mp4",
            "video_b": tmp_path / "b.mp4",
            "name": "hard",
            "scene_class": "hard",
        },
        gpu_profile="turbo",
        face_path="scrfd",
        report_path=tmp_path / "report.json",
        pair_log_path=tmp_path / "pairs.jsonl",
    )

    assert "--deferred-face-search" in command


def test_profile_can_measure_pose_free_architecture(tmp_path: Path) -> None:
    class Args:
        config = tmp_path / "config.json"
        registry = tmp_path / "registry.json"
        sample_fps = 0.0
        warmup_pairs = 15
        max_pairs = 600
        cpu_max_khz = 1_497_600
        deferred_recognition_batch_size = 2
        face_scan_hz = 10.0
        face_scan_max_edge = 224
        profile = False
        telemetry_interval = 0.05
        tegrastats = False
        gpu_profiles = ["turbo"]
        performance_lease = True
        target_label = None
        tracker_config = None
        calibration_json = None
        pose_max_nose_offset_ratio = None
        pose_max_calibration_disagreement_ratio = None
        topdown_pose = False

    command = PROFILE._replay_command(
        args=Args(),
        workload={
            "video_a": tmp_path / "a.mp4",
            "video_b": tmp_path / "b.mp4",
            "name": "hard",
            "scene_class": "hard",
        },
        gpu_profile="turbo",
        face_path="scrfd",
        report_path=tmp_path / "report.json",
        pair_log_path=tmp_path / "pairs.jsonl",
    )

    assert "--deferred-face-search" in command
    assert "--no-topdown-pose" in command


def test_nvpmodel_guard_temporarily_selects_maxn_super_and_restores(
    tmp_path: Path, monkeypatch
) -> None:
    helper = tmp_path / "smartcampus-jetson-performance"
    helper.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(PROFILE, "_performance_helper", lambda: helper)
    state = {"mode_id": 0}
    calls: list[int] = []

    def fake_query() -> dict[str, object]:
        mode_id = int(state["mode_id"])
        return {
            "mode_id": mode_id,
            "label": (
                "MODE_15W"
                if mode_id == 0
                else ("MODE_25W" if mode_id == 1 else "MAXN_SUPER")
            ),
            "raw": "",
        }

    def fake_set(mode_id: int) -> dict[str, object]:
        calls.append(int(mode_id))
        state["mode_id"] = int(mode_id)
        return {"mode_id": int(mode_id), "raw": ""}

    monkeypatch.setattr(PROFILE, "_query_nvpmodel", fake_query)
    monkeypatch.setattr(PROFILE, "_set_nvpmodel_mode", fake_set)

    with PROFILE._NvpmodelGuard(profile="maxn-super") as guard:
        assert state["mode_id"] == 2
        assert guard.active["label"] == "MAXN_SUPER"

    assert state["mode_id"] == 0
    assert calls == [2, 0]
    assert guard.changed is True
    assert guard.restored is True
    assert guard.after["mode_id"] == 0


def test_manifest_resolves_repo_relative_inputs(tmp_path: Path) -> None:
    video_a = tmp_path / "a.mp4"
    video_b = tmp_path / "b.mp4"
    passage_truth = tmp_path / "passage_truth.json"
    video_a.write_bytes(b"a")
    video_b.write_bytes(b"b")
    passage_truth.write_text("{}", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "workloads": [
                    {
                        "name": "easy",
                        "scene_class": "easy",
                        "video_a": str(video_a),
                        "video_b": str(video_b),
                        "passage_ground_truth": str(passage_truth),
                        "requirements": {
                            "min_peak_tracks_per_stream": 2,
                            "min_pipeline_pairs_per_second": 29.4,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    workloads = PROFILE.load_manifest(manifest)

    assert workloads[0]["name"] == "easy"
    assert workloads[0]["video_a"] == video_a.resolve()
    assert workloads[0]["passage_ground_truth"] == passage_truth.resolve()
    assert workloads[0]["requirements"] == {
        "min_peak_tracks_per_stream": 2.0,
        "min_pipeline_pairs_per_second": 29.4,
    }


def test_manifest_accepts_utf8_bom_from_windows_tools(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "workloads": [
                    {
                        "name": "portable",
                        "scene_class": "unlabelled",
                        "video_a": str(video),
                        "video_b": str(video),
                        "requirements": {},
                    }
                ]
            }
        ),
        encoding="utf-8-sig",
    )

    workloads = PROFILE.load_manifest(manifest)

    assert workloads[0]["name"] == "portable"


def test_replay_command_forwards_passage_shadow_and_workload_truth(tmp_path: Path) -> None:
    model = tmp_path / "successor.pt"
    truth = tmp_path / "truth.json"

    class Args:
        config = tmp_path / "config.json"
        registry = tmp_path / "registry.json"
        sample_fps = 0.0
        warmup_pairs = 0
        max_pairs = 600
        cpu_max_khz = 1_497_600
        deferred_recognition_batch_size = 0
        face_scan_hz = 10.0
        face_scan_max_edge = 224
        profile = False
        telemetry_interval = 0.05
        tegrastats = False
        gpu_profiles = ["turbo"]
        performance_lease = True
        target_label = None
        tracker_config = None
        calibration_json = None
        pose_max_nose_offset_ratio = None
        pose_max_calibration_disagreement_ratio = None
        topdown_pose = None
        passage_successor_model = model

    command = PROFILE._replay_command(
        args=Args(),
        workload={
            "video_a": tmp_path / "a.mp4",
            "video_b": tmp_path / "b.mp4",
            "name": "spent",
            "scene_class": "hard",
            "passage_ground_truth": truth,
        },
        gpu_profile="turbo",
        face_path="production",
        report_path=tmp_path / "report.json",
        pair_log_path=tmp_path / "pairs.jsonl",
    )

    assert command[command.index("--passage-successor-model") + 1] == str(model)
    assert command[command.index("--passage-ground-truth") + 1] == str(truth)


def test_manifest_rejects_unknown_requirement(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "workloads": [
                    {
                        "name": "crowd",
                        "scene_class": "hard",
                        "video_a": str(video),
                        "video_b": str(video),
                        "requirements": {"make_it_fast": 1},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    try:
        PROFILE.load_manifest(manifest)
    except ValueError as exc:
        assert "unknown requirement" in str(exc)
    else:
        raise AssertionError("unknown workload gates must fail closed")


def test_canonical_workloads_all_configure_qualification_requirements() -> None:
    manifest = json.loads(
        (MODULE_PATH.parent / "production_workloads.json").read_text(encoding="utf-8")
    )

    workloads = manifest["workloads"]
    assert workloads
    assert all(workload.get("requirements") for workload in workloads)
    timed_pair_gates = {
        workload["name"]: workload["requirements"].get("min_timed_pairs")
        for workload in workloads
    }
    assert timed_pair_gates == {
        "easy_session3_quiet": 180,
        "hard_session4_entry": 500,
        "hard_session2_sustained": 500,
    }


def test_comparison_groups_runs_without_a_fixed_fps_threshold() -> None:
    comparison = PROFILE._comparison(
        [
            {
                "scene_class": "hard",
                "face_path": "scrfd",
                "run_index": 1,
                "exit_code": 0,
                "report": {
                    "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
                    "model_batch_contract": {
                        "contract_ok": True,
                        "adapter_name": "offline-replay",
                        "stream_order": ["A", "B"],
                    },
                    "body_reid": {"enabled": False},
                    "pipeline_pairs_per_second": 10.0,
                    "replay_pairs_per_second_including_read": 9.0,
                    "cycle_ms": {"p95_ms": 100.0},
                    "full_pair_ms_including_replay_read": {"p95_ms": 110.0},
                    "profile": {
                        "telemetry_summary": {
                            "gpu_temp_c": {"max": 60.0},
                            "board_power_w": {"max": 9.0},
                            "process_rss_mib": {"max": 3000.0},
                            "process_pss_mib": {"max": 2500.0},
                        }
                    },
                },
            }
        ]
    )

    assert comparison["hard::scrfd"]["pipeline_pairs_per_second"]["median"] == 10.0
    assert comparison["hard::scrfd"]["max_gpu_temp_c"]["max"] == 60.0
    assert comparison["hard::scrfd"]["max_board_power_w"]["max"] == 9.0
    assert comparison["hard::scrfd"]["max_process_pss_mib"]["max"] == 2500.0
    assert comparison["hard::scrfd"]["execution_contract_ok"] is True


def test_comparison_rejects_missing_adapter_contract_metadata() -> None:
    comparison = PROFILE._comparison(
        [
            {
                "scene_class": "hard",
                "face_path": "scrfd",
                "run_index": 1,
                "exit_code": 0,
                "report": {
                    "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
                    "pipeline_pairs_per_second": 10.0,
                },
            }
        ]
    )

    assert comparison["hard::scrfd"]["execution_contract_ok"] is False


def test_trace_summary_preserves_failed_run_terminal_evidence(tmp_path: Path) -> None:
    trace = tmp_path / "run.pairs.jsonl"
    trace.write_text(
        json.dumps(
            {
                "record_type": "run_end",
                "completed_normally": False,
                "error": "RuntimeException: out of memory",
                "telemetry_samples": [
                    {
                        "elapsed_s": 1.0,
                        "memory": {
                            "process_rss_bytes": 4000 * 1024**2,
                            "memory_available_bytes": 1500 * 1024**2,
                        },
                    }
                ],
                "tegrastats": {"lines": ["RAM 1/2GB"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = PROFILE._trace_summary(trace)

    assert summary["terminal"]["completed_normally"] is False
    assert summary["terminal"]["error"] == "RuntimeException: out of memory"
    assert summary["terminal"]["telemetry_sample_count"] == 1
    assert summary["terminal"]["telemetry"]["process_rss_mib_max"] == 4000.0
    assert summary["terminal"]["telemetry"]["memory_available_mib_min"] == 1500.0


def test_trace_summary_reads_streamed_telemetry_records(tmp_path: Path) -> None:
    trace = tmp_path / "streamed.pairs.jsonl"
    trace.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "record_type": "telemetry",
                        "sample": {
                            "sample_index": 4,
                            "elapsed_s": 0.5,
                            "memory": {
                                "process_rss_bytes": 3500 * 1024**2,
                                "memory_available_bytes": 1800 * 1024**2,
                            },
                            "gpu_utilization_pct": 72.0,
                        },
                    }
                ),
                json.dumps(
                    {
                        "record_type": "run_end",
                        "completed_normally": True,
                        "telemetry_sample_count": 1,
                        "tegrastats": {"lines": []},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = PROFILE._trace_summary(trace)

    assert summary["terminal"]["telemetry_sample_count"] == 1
    assert summary["terminal"]["telemetry"]["process_rss_mib_max"] == 3500.0
    assert summary["terminal"]["telemetry"]["gpu_utilization_pct_max"] == 72.0


def test_trace_summary_measures_crowd_and_overlap_coverage(tmp_path: Path) -> None:
    trace_path = tmp_path / "crowd.pairs.jsonl"
    records = [
        {
            "record_type": "pair",
            "phase": "timed",
            "pair_index": 1,
            "face_batch_size": 3,
            "streams": [
                {
                    "tracks": [
                        {"bbox": [0, 0, 100, 100]},
                        {"bbox": [20, 0, 120, 100]},
                    ]
                },
                {"tracks": [{"bbox": [0, 0, 50, 50]}]},
            ],
        },
        {
            "record_type": "pair",
            "phase": "timed",
            "pair_index": 2,
            "face_batch_size": 1,
            "streams": [{"tracks": []}, {"tracks": []}],
        },
    ]
    trace_path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    summary = PROFILE._trace_summary(trace_path)

    assert summary["coverage"]["timed_pair_count"] == 2
    assert summary["coverage"]["peak_tracks_per_stream"] == 2
    assert summary["coverage"]["peak_face_batch_size"] == 3
    assert summary["coverage"]["face_candidate_pair_count"] == 2
    assert summary["coverage"]["overlap_pairs_iou_0_25"] == 1
    assert summary["coverage"]["overlap_pairs_iou_0_50"] == 1
    assert summary["coverage"]["maximum_person_box_iou"] == 0.666667


def test_pose_flicker_summary_counts_only_bounded_visible_eligible_gaps() -> None:
    def pair(index: int, time_ms: float, pose: bool | None, *, y2: int = 540):
        tracks = []
        if pose is not None:
            tracks.append(
                {
                    "track_id": 7,
                    "bbox": [100, 20, 400, y2],
                    "pose_keypoints": [[10.0, 10.0, 0.9]] if pose else None,
                }
            )
        return {
            "record_type": "pair",
            "phase": "timed",
            "pair_index": index,
            "capture_positions": [{"time_ms": time_ms}],
            "model_batch_input": {"frame_specs": [{"shape": [540, 960, 3]}]},
            "streams": [{"tracks": tracks}],
        }

    records = [
        pair(1, 0.0, True),
        pair(2, 66.667, False),
        pair(3, 133.333, False),
        pair(4, 200.0, True),
        pair(5, 266.667, None),  # tracker absence breaks the halo/flicker run
        pair(6, 333.333, False),
        pair(7, 400.0, True),
        pair(8, 466.667, False, y2=400),  # outside direct close-person gate
        pair(9, 533.333, True),
    ]

    summary = PROFILE._pose_flicker_summary(records)

    assert summary["bounded_gap_count"] == 1
    assert summary["max_gap_ms"] == 200.0
    assert summary["max_missing_pair_count"] == 2
    assert summary["largest_gaps"] == [
        {
            "stream_index": 0,
            "track_id": 7,
            "missing_pair_count": 2,
            "gap_ms": 200.0,
            "before_pair_index": 1,
            "after_pair_index": 4,
        }
    ]


def test_trace_summary_preserves_tail_attribution_fields(tmp_path: Path) -> None:
    trace_path = tmp_path / "tail.pairs.jsonl"
    trace_path.write_text(
        json.dumps(
            {
                "record_type": "pair",
                "phase": "timed",
                "pair_index": 17,
                "full_pair_ms": 41.25,
                "pipeline_ms": 36.5,
                "read_ms_by_stream": [2.0, 3.0],
                "stage_sum_ms": 31.0,
                "unattributed_pipeline_ms": 5.5,
                "recognition_prepare_ms": 1.5,
                "tracker_call_ms": 28.0,
                "predict_breakdown_ms": {
                    "preprocess": 12.0,
                    "inference": 8.0,
                    "postprocess": 4.0,
                },
                "pose_decode_ms": 0.3,
                "tracking_ms": 1.7,
                "tracking_ms_by_stream": [0.8, 0.9],
                "adaface_embed_ms": 0.4,
                "matching_ms": 0.1,
                "face_batch_size": 1,
                "forensic_trace": {
                    "detector": {
                        "segments": [
                            {
                                "from": "preprocess_end",
                                "to": "inference_end",
                                "wall_ms": 8.0,
                                "process_cpu_ms": 4.0,
                                "thread_cpu_ms": 3.2,
                                "native_thread_id": 88,
                                "cpu_core_start": 5,
                                "cpu_core_end": 5,
                                "cpu_migrated": False,
                            }
                        ]
                    }
                },
                "streams": [{"tracks": []}, {"tracks": []}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = PROFILE._trace_summary(trace_path)
    slowest = summary["slowest_pairs"][0]

    assert slowest["pair_index"] == 17
    assert slowest["read_ms_by_stream"] == [2.0, 3.0]
    assert slowest["stage_sum_ms"] == 31.0
    assert slowest["unattributed_pipeline_ms"] == 5.5
    assert slowest["predict_breakdown_ms"]["inference"] == 8.0
    assert slowest["tracking_ms_by_stream"] == [0.8, 0.9]
    assert slowest["scrfd_ms_by_stream"] == [None, None]
    assert slowest["quality_ms_by_stream"] == [None, None]
    assert slowest["face_checks_by_stream"] == [None, None]
    assert slowest["candidate_count_by_stream"] == [None, None]
    assert summary["slowest_pipeline_pairs"][0]["pair_index"] == 17
    detector_cpu = summary["stage_cpu"]["detector:preprocess_end->inference_end"]
    assert detector_cpu["wall_ms"]["median"] == 8.0
    assert detector_cpu["process_cpu_ms"]["median"] == 4.0
    assert detector_cpu["mean_process_cpu_per_wall"] == 0.5
    assert detector_cpu["mean_thread_cpu_per_wall"] == 0.4
    assert detector_cpu["cpu_core_counts"] == {"5": 1}
    assert detector_cpu["native_thread_counts"] == {"88": 1}


def test_qualification_fails_when_scene_coverage_is_missing() -> None:
    report = {
        "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "model_batch_contract": {
            "contract_ok": True,
            "adapter_name": "offline-replay",
            "stream_order": ["A", "B"],
        },
        "pipeline_pairs_per_second": 40.0,
        "cycle_ms": {"p95_ms": 28.0},
        "identity_outcomes": {
            "target_candidate_frames_by_stream": [12, 0],
            "target_accepted_frames_by_stream": [10, 0],
            "target_accepted_track_counts_by_stream": [2, 0],
        },
    }

    qualification = PROFILE._qualification(
        requirements={
            "min_peak_tracks_per_stream": 4,
            "min_overlap_pairs_iou_0_50": 10,
            "min_pipeline_pairs_per_second": 29.4,
            "min_target_accepted_frames": 10,
            "min_target_accepted_tracks": 2,
        },
        exit_code=0,
        report=report,
        trace={
            "coverage": {
                "peak_tracks_per_stream": 1,
                "overlap_pairs_iou_0_50": 0,
            }
        },
    )

    assert qualification["passed"] is False
    assert qualification["checks"]["min_peak_tracks_per_stream"]["passed"] is False
    assert qualification["checks"]["min_pipeline_pairs_per_second"]["passed"] is True
    assert qualification["checks"]["min_target_accepted_frames"]["passed"] is True


def test_successful_execution_without_requirements_is_unqualified() -> None:
    qualification = PROFILE._qualification(
        requirements={},
        exit_code=0,
        report={
            "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
            "model_batch_contract": {
                "contract_ok": True,
                "adapter_name": "offline-replay",
                "stream_order": ["A", "B"],
            },
            "body_reid": {"enabled": False},
        },
        trace={},
    )

    assert qualification["execution_passed"] is True
    assert qualification["requirements_configured"] is False
    assert qualification["requirements_passed"] is False
    assert qualification["status"] == "unqualified"
    assert qualification["passed"] is False


def test_qualification_fails_closed_for_missing_and_non_finite_metrics() -> None:
    report = {
        "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "model_batch_contract": {
            "contract_ok": True,
            "adapter_name": "offline-replay",
            "stream_order": ["A", "B"],
        },
        "pipeline_pairs_per_second": float("nan"),
        "cycle_ms": {"p95_ms": float("inf")},
    }

    qualification = PROFILE._qualification(
        requirements={
            "min_timed_pairs": 500,
            "min_pipeline_pairs_per_second": 29.4,
            "max_cycle_p95_ms": 33.5,
        },
        exit_code=0,
        report=report,
        trace={"coverage": {}},
    )

    assert qualification["status"] == "failed"
    assert qualification["checks"]["min_timed_pairs"]["actual"] is None
    assert qualification["checks"]["min_pipeline_pairs_per_second"]["actual"] is None
    assert qualification["checks"]["max_cycle_p95_ms"]["actual"] is None
    assert qualification["passed"] is False


def test_enforced_qualification_exits_nonzero_for_unqualified_result() -> None:
    result = {
        "qualification": {"status": "unqualified", "passed": False},
        "gpu_clock_sensitivity": {"status": "not_requested"},
    }

    assert PROFILE._should_exit_nonzero(
        result,
        enforce_gates=True,
        gpu_profile_count=1,
    ) is True
    assert PROFILE._should_exit_nonzero(
        result,
        enforce_gates=False,
        gpu_profile_count=1,
    ) is False


def test_console_summary_keeps_full_pair_evidence_out_of_terminal(tmp_path: Path) -> None:
    summary = PROFILE._console_summary(
        {
            "qualification": {"passed": True},
            "service": {"restored_and_verified": True},
            "comparison": {"hard::scrfd": {"runs": 1}},
            "runs": [
                {
                    "workload": "hard",
                    "effective_face_path": "scrfd",
                    "run_index": 1,
                    "exit_code": 0,
                    "duration_seconds": 12.0,
                    "trace": {
                        "coverage": {"peak_tracks_per_stream": 2},
                        "slowest_pairs": [{"streams": [{"tracks": ["large"]}]}],
                    },
                    "qualification": {
                        "passed": True,
                        "checks": {"process_succeeded": {"passed": True}},
                    },
                }
            ],
        },
        tmp_path / "full.json",
    )

    assert summary["runs"][0]["coverage"] == {"peak_tracks_per_stream": 2}
    assert "slowest_pairs" not in summary["runs"][0]
    assert summary["full_report"].endswith("full.json")


def _gpu_report(
    profile: str,
    *,
    cycle_mean: float = 100.0,
    cycle_p95: float = 120.0,
    throughput: float = 10.0,
    timed_pairs: int = 3,
) -> dict[str, object]:
    clock = 612 if profile == "balanced" else 816
    timed_snapshot = {
        "gpu_clock_mhz": clock,
        "emc_clock_mhz": 3199,
        "emc_locked": True,
        "cpu_governors": {"policy0": "performance"},
        "cpu_max_mhz": {"policy0": 1728.0},
    }
    return {
        "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "completed_normally": True,
        "detector_model": "yolo.pt",
        "detector_task": "pose",
        "face_path": "scrfd",
        "workload": {"scene_name": "crowd", "scene_class": "hard"},
        "input_videos": [{"sha256": "a"}, {"sha256": "b"}],
        "warmup_pairs": 1,
        "timed_pairs": timed_pairs,
        "sample_every": [1, 1],
        "requested_sample_fps": 30.0,
        "effective_sample_fps": 30.0,
        "tracker_frame_rates": [30.0, 30.0],
        "frame_accounting": {
            "read_frames_by_stream": [timed_pairs + 1, timed_pairs + 1],
            "processed_pairs": timed_pairs + 1,
            "warmup_pairs": 1,
            "timed_pairs": timed_pairs,
            "sample_every_by_stream": [1, 1],
        },
        "cycle_ms": {"count": timed_pairs, "mean_ms": cycle_mean, "p95_ms": cycle_p95},
        "pipeline_pairs_per_second": throughput,
        "gpu_profile": {
            "requested_profile": profile,
            "requested_clock_mhz": clock,
            "actual_profile": profile,
            "actual_clock_mhz": clock,
            "clock_mhz_at_timed_start": clock,
            "clock_mhz_at_timed_end": clock,
            "reached_before_timed": True,
            "reached_at_timed_end": True,
            "timed_interval_verified": True,
            "verification_required": True,
            "emc_clock_mhz": 3199,
            "emc_locked": True,
            "cpu_governors": {"policy0": "performance"},
            "cpu_max_mhz": {"policy0": 1728.0},
            "emc_locked_at_timed_start": True,
            "emc_locked_at_timed_end": True,
            "timed_start": timed_snapshot,
            "timed_end": dict(timed_snapshot),
        },
        "run_metadata": {
            "config_sha256": "config",
            "git_commit": "commit",
            "benchmark_source_sha256": "benchmark",
            "production_adapter_source_sha256": "adapter",
            "shared_execution_module_sha256": "shared",
            "runtime_provenance": {
                "schema_version": 1,
                "complete": True,
                "combined_digest_sha256": "combined",
                "source": {"digest_sha256": "source"},
                "artifacts": {"digest_sha256": "artifacts"},
            },
        },
    }


def test_gpu_clock_sensitivity_reports_delta_for_aligned_full_runs() -> None:
    balanced = _gpu_report("balanced", cycle_mean=120.0, cycle_p95=150.0, throughput=8.0)
    boosted = _gpu_report("boosted", cycle_mean=100.0, cycle_p95=125.0, throughput=10.0)

    evidence = PROFILE._gpu_sensitivity_evidence(balanced, boosted)

    assert evidence["status"] == "available"
    assert evidence["label"] == "gpu-clock-sensitivity"
    assert evidence["throughput_delta_pct"] == 25.0
    assert evidence["cycle_mean_delta_ms"] == -20.0


def test_gpu_clock_sensitivity_accepts_matching_synced_trees_without_git_metadata() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted")
    balanced["run_metadata"]["git_commit"] = None
    boosted["run_metadata"]["git_commit"] = None

    evidence = PROFILE._gpu_sensitivity_evidence(balanced, boosted)

    assert evidence["status"] == "available"


def test_gpu_clock_sensitivity_refuses_missing_runtime_provenance() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted")
    balanced["run_metadata"].pop("runtime_provenance")

    evidence = PROFILE._gpu_sensitivity_evidence(balanced, boosted)

    assert evidence["status"] == "unavailable"
    assert evidence["runtime_provenance"]["status"] == "unsupported"
    assert any("runtime provenance" in item for item in evidence["mismatches"])


def test_gpu_clock_sensitivity_refuses_different_runtime_provenance() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted")
    boosted["run_metadata"]["runtime_provenance"] = {
        "schema_version": 1,
        "complete": True,
        "combined_digest_sha256": "different",
        "source": {"digest_sha256": "source"},
        "artifacts": {"digest_sha256": "different-artifacts"},
    }

    evidence = PROFILE._gpu_sensitivity_evidence(balanced, boosted)

    assert evidence["status"] == "unavailable"
    assert evidence["runtime_provenance"]["status"] == "different"
    assert evidence["runtime_provenance"]["differences"] == ["artifacts"]


def test_gpu_profile_order_counterbalances_adjacent_pairs() -> None:
    assert PROFILE._gpu_profile_order(["balanced", "boosted"], 1) == [
        "balanced",
        "boosted",
    ]
    assert PROFILE._gpu_profile_order(["balanced", "boosted"], 2) == [
        "boosted",
        "balanced",
    ]
    assert PROFILE._gpu_profile_order(["boosted"], 2) == ["boosted"]


def test_gpu_clock_sensitivity_fails_closed_on_unequal_sampling_counts() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted", timed_pairs=2)

    evidence = PROFILE._gpu_sensitivity_evidence(balanced, boosted)

    assert evidence["status"] == "unavailable"
    assert any("sampling timed_pairs" in item for item in evidence["mismatches"])


def test_gpu_clock_sensitivity_fails_closed_when_profile_not_reached() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted")
    boosted["gpu_profile"]["reached_before_timed"] = False

    evidence = PROFILE._gpu_sensitivity_evidence(balanced, boosted)

    assert evidence["status"] == "unavailable"
    assert any("before timed inference" in item for item in evidence["mismatches"])


def test_gpu_clock_sensitivity_fails_closed_when_terminal_clock_drops() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted")
    boosted["gpu_profile"]["clock_mhz_at_timed_end"] = 612
    boosted["gpu_profile"]["reached_at_timed_end"] = False
    boosted["gpu_profile"]["timed_interval_verified"] = False
    boosted["gpu_profile"]["timed_end"]["gpu_clock_mhz"] = 612

    evidence = PROFILE._gpu_sensitivity_evidence(balanced, boosted)

    assert evidence["status"] == "unavailable"
    assert any("timed end" in item or "reached_at_timed_end" in item for item in evidence["mismatches"])


def test_gpu_clock_sensitivity_aggregate_requires_every_pair() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted")
    records = [
        {
            "workload": "crowd",
            "effective_face_path": "scrfd",
            "run_index": 1,
            "gpu_profile": "balanced",
            "report": balanced,
        },
        {
            "workload": "crowd",
            "effective_face_path": "scrfd",
            "run_index": 1,
            "gpu_profile": "boosted",
            "report": boosted,
        },
        {
            "workload": "crowd",
            "effective_face_path": "scrfd",
            "run_index": 2,
            "gpu_profile": "balanced",
            "report": balanced,
        },
    ]

    result = PROFILE._gpu_clock_sensitivity(
        records,
        requested_profiles=["balanced", "boosted"],
        expected_pairs=[
            ("crowd", 1, "scrfd"),
            ("crowd", 2, "scrfd"),
            ("crowd", 3, "scrfd"),
        ],
    )

    assert result["status"] == "unavailable"
    assert result["available_pair_count"] == 1
    assert result["expected_pair_count"] == 3
    missing_pair = result["pairs"][1]
    assert missing_pair["evidence"]["missing_profiles"] == ["boosted"]
    assert result["pairs"][2]["evidence"]["missing_profiles"] == [
        "balanced",
        "boosted",
    ]


def test_gpu_clock_sensitivity_exposes_missing_replay_report() -> None:
    result = PROFILE._gpu_clock_sensitivity(
        [
            {
                "workload": "crowd",
                "effective_face_path": "scrfd",
                "run_index": 1,
                "gpu_profile": "balanced",
                "report": _gpu_report("balanced"),
            },
            {
                "workload": "crowd",
                "effective_face_path": "scrfd",
                "run_index": 1,
                "gpu_profile": "boosted",
                "report": None,
            },
        ],
        requested_profiles=["balanced", "boosted"],
    )

    assert result["status"] == "unavailable"
    assert result["pairs"][0]["evidence"]["missing_reports"] == ["boosted"]


def test_gpu_clock_sensitivity_aggregate_exposes_invalid_pair() -> None:
    balanced = _gpu_report("balanced")
    boosted = _gpu_report("boosted")
    invalid_boosted = _gpu_report("boosted", timed_pairs=2)
    records = [
        {
            "workload": "crowd",
            "effective_face_path": "scrfd",
            "run_index": run_index,
            "gpu_profile": profile,
            "report": report,
        }
        for run_index, profile, report in (
            (1, "balanced", balanced),
            (1, "boosted", boosted),
            (2, "balanced", balanced),
            (2, "boosted", invalid_boosted),
        )
    ]

    result = PROFILE._gpu_clock_sensitivity(
        records,
        requested_profiles=["balanced", "boosted"],
    )

    assert result["status"] == "unavailable"
    assert result["available_pair_count"] == 1
    assert result["pairs"][1]["evidence"]["status"] == "unavailable"
    assert any("sampling timed_pairs" in item for item in result["pairs"][1]["evidence"]["mismatches"])


def test_execution_contract_accepts_shared_slack_body_reid_owner() -> None:
    report = {
        "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "model_batch_contract": {
            "contract_ok": True,
            "adapter_name": "offline-replay",
            "stream_order": ["A", "B"],
        },
        "body_reid": {
            "enabled": True,
            "runtime_name": "tensorrt-fp16/test",
            "execution_owner": "shared_slack_queue",
            "refresh_ms": 500.0,
            "max_request_age_ms": 250.0,
            "max_pending": 16,
            "queue": {
                "refresh_ms": 500.0,
                "max_request_age_ms": 250.0,
                "max_pending": 16,
            },
        },
    }

    assert PROFILE._execution_contract_ok(report) is True


def test_execution_contract_accepts_v32_as_temporary_body_reid_owner_without_second_queue() -> None:
    report = {
        "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "model_batch_contract": {
            "contract_ok": True,
            "adapter_name": "offline-replay",
            "stream_order": ["A", "B"],
        },
        "body_reid": {
            "enabled": True,
            "runtime_name": "tensorrt-fp16/test",
            "execution_owner": "v32_passage",
            "queue": None,
        },
        "passage": {"enabled": True},
        "production_passage": {
            "runtime_mode": PROFILE.PRODUCTION_PASSAGE_MODE,
            "runtime_profile_sha256": PROFILE.PRODUCTION_PASSAGE_PROFILE_SHA256,
        },
    }

    assert PROFILE._execution_contract_ok(report) is True
    report["body_reid"]["queue"] = {"pending": 0}
    assert PROFILE._execution_contract_ok(report) is False


def test_execution_contract_fails_closed_on_wrong_production_passage_profile() -> None:
    report = {
        "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "model_batch_contract": {
            "contract_ok": True,
            "adapter_name": "offline-replay",
            "stream_order": ["A", "B"],
        },
        "body_reid": {
            "enabled": True,
            "runtime_name": "tensorrt-fp16/test",
            "execution_owner": "v32_passage",
            "queue": None,
        },
        "passage": {"enabled": True},
        "production_passage": {
            "runtime_mode": PROFILE.PRODUCTION_PASSAGE_MODE,
            "runtime_profile_sha256": "wrong",
        },
    }
    assert PROFILE._execution_contract_ok(report) is False
    report["production_passage"]["runtime_profile_sha256"] = (
        PROFILE.PRODUCTION_PASSAGE_PROFILE_SHA256
    )
    assert PROFILE._execution_contract_ok(report) is True


def test_execution_contract_fails_closed_when_enabled_body_reid_is_not_live_parity() -> None:
    report = {
        "pipeline_execution_contract": PROFILE.PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "model_batch_contract": {
            "contract_ok": True,
            "adapter_name": "offline-replay",
            "stream_order": ["A", "B"],
        },
        "body_reid": {
            "enabled": True,
            "runtime_name": None,
            "execution_owner": "shared_slack_queue",
            "refresh_ms": 500.0,
            "max_request_age_ms": 250.0,
            "max_pending": 16,
            "queue": {
                "refresh_ms": 500.0,
                "max_request_age_ms": 250.0,
                "max_pending": 16,
            },
        },
        "passage": {"enabled": False},
    }

    assert PROFILE._execution_contract_ok(report) is False
    report["body_reid"]["runtime_name"] = "tensorrt-fp16/test"
    assert PROFILE._execution_contract_ok(report) is True


def test_offline_profile_refuses_active_validation_audit() -> None:
    with pytest.raises(RuntimeError, match="validation audit is active"):
        PROFILE._assert_recorder_allows_engine_outage(
            {"validation_audit_active": True, "validation_audit_current_time_in_scope": True}
        )


def test_offline_profile_refuses_audit_collection_window_even_between_captures() -> None:
    with pytest.raises(RuntimeError, match="collection window"):
        PROFILE._assert_recorder_allows_engine_outage(
            {"validation_audit_active": False, "validation_audit_current_time_in_scope": True}
        )


def test_offline_profile_allows_engine_outage_outside_audit_window() -> None:
    PROFILE._assert_recorder_allows_engine_outage(
        {"validation_audit_active": False, "validation_audit_current_time_in_scope": False}
    )
