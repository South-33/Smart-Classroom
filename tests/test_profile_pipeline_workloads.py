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
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    workloads = PROFILE.load_manifest(manifest)

    assert workloads[0]["name"] == "easy"
    assert workloads[0]["video_a"] == video_a.resolve()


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
