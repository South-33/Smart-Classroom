from __future__ import annotations

import importlib.util
import json
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "pipeline" / "evaluation" / "profile.py"
SPEC = importlib.util.spec_from_file_location("profile_pipeline_workloads", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
PROFILE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


def test_profiler_invokes_the_canonical_replay_adapter() -> None:
    assert PROFILE.BENCHMARK == MODULE_PATH.with_name("replay.py")
    assert PROFILE.BENCHMARK.is_file()


def test_manifest_resolves_repo_relative_inputs(tmp_path: Path) -> None:
    video_a = tmp_path / "a.mp4"
    video_b = tmp_path / "b.mp4"
    video_a.write_bytes(b"a")
    video_b.write_bytes(b"b")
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
    assert workloads[0]["requirements"] == {
        "min_peak_tracks_per_stream": 2.0,
        "min_pipeline_pairs_per_second": 29.4,
    }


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
                    "pipeline_pairs_per_second": 10.0,
                    "replay_pairs_per_second_including_read": 9.0,
                    "cycle_ms": {"p95_ms": 100.0},
                    "full_pair_ms_including_replay_read": {"p95_ms": 110.0},
                    "profile": {
                        "telemetry_summary": {
                            "gpu_temp_c": {"max": 60.0},
                            "process_rss_mib": {"max": 3000.0},
                        }
                    },
                },
            }
        ]
    )

    assert comparison["hard::scrfd"]["pipeline_pairs_per_second"]["median"] == 10.0
    assert comparison["hard::scrfd"]["max_gpu_temp_c"]["max"] == 60.0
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
