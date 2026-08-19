from __future__ import annotations

import json
from pathlib import Path

from pipeline.evaluation.forensic_report import generate_report


def test_forensic_report_embeds_every_pair_and_telemetry_sample(tmp_path: Path) -> None:
    summary_path = tmp_path / "run01.json"
    pair_log_path = tmp_path / "run01.pairs.jsonl"
    summary_path.write_text(
        json.dumps(
            {
                "completed_normally": True,
                "face_path": "pose",
                "workload": {"name": "example"},
                "timed_pairs": 2,
            }
        ),
        encoding="utf-8",
    )
    records = [
        {
            "record_type": "metadata",
            "scene_name": "example",
            "face_path": "pose",
            "run_metadata": {
                "input_videos": [
                    {"path": "/tmp/A.avi", "width": 1920, "height": 1080, "native_fps": 30.0},
                    {"path": "/tmp/B.avi", "width": 1920, "height": 1080, "native_fps": 30.0},
                ]
            },
        },
        {
            "record_type": "pair",
            "pair_index": 1,
            "capture_positions": [{"time_ms": 100.0}, {"time_ms": 100.0}],
            "production_cycle_ms": 20.0,
            "pipeline_ms": 19.0,
            "full_pair_ms": 60.0,
            "cadence_budget_ms": 33.333,
            "cadence_overrun_ms": 0.0,
            "predict_breakdown_ms": {"preprocess": 1.0, "inference": 7.0, "postprocess": 0.5},
            "topdown_pose_breakdown_ms": {"preprocess": 4.0, "inference": 3.0, "postprocess": 0.3},
            "topdown_pose_instances": {"fresh": 1, "cached": 0},
            "tracking_ms": 1.0,
            "recognition_prepare_ms": 0.2,
            "unattributed_pipeline_ms": 0.1,
            "deferred_recognition": {
                "adaface_ms": 0.0,
                "matching_ms": 0.0,
                "batch_size": 0,
                "pending_before_by_stream": [0, 0],
            },
            "streams": [
                {"detection_count": 1, "track_count": 1, "candidate_count": 0},
                {"detection_count": 0, "track_count": 0, "candidate_count": 0},
            ],
            "forensic_trace": {
                "detector": {"segments": [{}, {"thread_cpu_per_wall": 0.6, "process_cpu_per_wall": 0.8}]},
                "pair": {"segments": [{}, {}, {"thread_cpu_per_wall": 0.7, "process_cpu_per_wall": 0.9}]},
            },
        },
        {
            "record_type": "pair",
            "pair_index": 2,
            "capture_positions": [{"time_ms": 133.333}, {"time_ms": 133.333}],
            "production_cycle_ms": 35.0,
            "pipeline_ms": 20.0,
            "full_pair_ms": 65.0,
            "cadence_budget_ms": 33.333,
            "cadence_overrun_ms": 1.667,
            "predict_breakdown_ms": {"preprocess": 1.0, "inference": 7.1, "postprocess": 0.5},
            "topdown_pose_breakdown_ms": {},
            "topdown_pose_instances": {"fresh": 0, "cached": 0},
            "tracking_ms": 1.1,
            "recognition_prepare_ms": 0.3,
            "unattributed_pipeline_ms": 0.1,
            "deferred_recognition": {
                "adaface_ms": 10.0,
                "matching_ms": 0.1,
                "batch_size": 1,
                "pending_before_by_stream": [1, 0],
            },
            "streams": [
                {"detection_count": 1, "track_count": 1, "candidate_count": 1},
                {"detection_count": 1, "track_count": 1, "candidate_count": 0},
            ],
            "forensic_trace": {
                "detector": {"segments": [{}, {"thread_cpu_per_wall": 0.55, "process_cpu_per_wall": 0.75}]},
                "pair": {"segments": [{}, {}, {"thread_cpu_per_wall": 0.65, "process_cpu_per_wall": 0.85}]},
            },
        },
        {
            "record_type": "telemetry",
            "sample": {
                "sample_index": 0,
                "elapsed_s": 0.0,
                "gpu_utilization_pct": 50.0,
                "cpu": {"process_cpu_pct": 130.0, "utilization_pct_by_core": {"cpu0": 20.0, "cpu1": 80.0}},
                "memory": {
                    "memory_available_bytes": 2 * 1024**3,
                    "memory_used_bytes": 5 * 1024**3,
                    "process_rss_bytes": 4 * 1024**3,
                    "swap_used_bytes": 1024**3,
                    "pytorch_cuda_allocated_bytes": 64 * 1024**2,
                },
                "process_smaps_rollup": {"pss_bytes": 3 * 1024**3},
                "power": {"board_power_w": 8.5, "rails": {}},
                "thermal": {"gpu_temp_c": 55.0, "cpu_temp_c": 56.0, "oc3_count": 18},
                "clocks": {"gpu_clock_hz": 816_000_000},
                "process_scheduler": {"threads": 16},
                "system_scheduler": {"procs_running": 2, "procs_blocked": 0},
            },
        },
    ]
    pair_log_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")

    output = generate_report(summary_path)
    html = output.read_text(encoding="utf-8")

    assert output.name == "run01.forensic.html"
    assert "Production cycle timeline" in html
    assert "Telemetry sample explorer" in html
    assert '"pair_count":2' in html
    assert '"telemetry_count":1' in html
    assert '"overrun_count":1' in html
    assert '"pair":2' in html
    assert '"gpu_util_pct":50.0' in html
