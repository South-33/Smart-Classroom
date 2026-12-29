from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from jetson.deploy.record_engine_health import (
    RotatingJsonlWriter,
    build_health_record,
    read_status_document,
)


def _status(*, published_at_ns: int) -> dict[str, object]:
    return {
        "schema_version": 1,
        "published_at_monotonic_ns": published_at_ns,
        "state": "running",
        "pid": 4321,
        "engine_run_id": "run-123",
        "error": None,
        "health": {
            "uptime_seconds": 3600.0,
            "batching_ratio": 1.0,
            "batch_rate": {"current_2s": 28.5},
            "global_stages": {
                "status_ms": {"lifetime_max": 11.5, "max_30s": 4.2},
                "gallery_flush_ms": {"lifetime_max": 3544.0, "max_30s": 88.5, "private": "Private Person"},
                "deferred_adaface_ms": {"current_2s": 10.2, "p95_30s": 12.3},
                "yolo_ms": {"p50_30s": 14.5, "p95_30s": 18.0},
                "batch_total_ms": {"p50_30s": 26.0, "p95_30s": 36.0},
                "batch_cycle_ms": {"max_30s": 24.5},
                "batch_wait_ms": {"p50_30s": 8.0},
                "passage_ms": {
                    "current_2s": 1.2,
                    "p50_30s": 1.1,
                    "p95_30s": 7.4,
                },
            },
            "memory_available_bytes": 1_500_000_000,
            "memory_pressure": "normal",
            "process_rss_bytes": 3_800_000_000,
            "process_rss_anon_bytes": 3_200_000_000,
            "process_vm_swap_bytes": 300_000_000,
            "swap_used_bytes": 2_000_000_000,
            "pytorch_cuda_allocated_bytes": 365_000_000,
            "pytorch_cuda_reserved_bytes": 463_000_000,
            "cpu_temp_c": 60.0,
            "gpu_temp_c": 58.5,
            "board_power_w": 11.25,
            "gpu_clock_hz": 816_000_000,
            "emc_clock_hz": 3_199_000_000,
            "oc3_count": 18,
            "performance_profile_active": True,
            "performance_oc3_fallback_mhz": 816,
            "effective_config_sha256": "config-sha",
            "anti_spoof": {
                "pending": 2,
                "approved_for_id": 1,
                "status_counts": {"live": 42, "ambiguous": 18, "spoof": 1, "private": "Private Person"},
                "private": "Private Person",
            },
            "face_gallery": {
                "enabled": True, "captured": 7, "skipped_quality": 12,
                "lifecycle": {"last_refresh_at": 12345.5, "last_refresh_ms": 3478.0, "error": "Private Person"},
                "quality_rejections": {
                    "A": {"Low sharpness": 9, "Too bright": 5, "Private Person": 1},
                    "B": {"Small native face": 4},
                    "Private Person": {"Low light": 2},
                },
                "private": "Private Person",
            },
        },
        "streams": {
            "A": {
                "processed": {"current_2s": 28.5, "current_30s": 28.4},
                "detector_signal": {
                    "enabled": True,
                    "usable": False,
                    "luma": 19.5,
                    "contrast": 10.2,
                },
                "capture_health": {
                    "capture": {"current_2s": 29.9, "current_30s": 29.8},
                    "capture_freshness": {
                        "current_delivered_fps": 29.9,
                        "current_unique_fps": 29.9,
                        "repeat_ratio": 0.0,
                        "max_repeat_run": 0,
                    },
                    "latest_frame_age_ms": 20.0,
                    "reader_restarts": 0,
                    "camera_reconnects": 0,
                    "ring_no_free_slots": 0,
                    "scheduler_state": "healthy",
                },
                "tracks": [{"decision_label": "Private Person"}],
            },
            "B": {
                "frame_index": 42,
                "processed": {"current_2s": 28.5, "current_30s": 28.4},
                "exposure": {
                    "adaptive_exposure_enabled": True,
                    "adaptive_exposure_control_name": "gain",
                    "adaptive_exposure_measured_luma": 38.0,
                    "adaptive_exposure_target_luma": 233.0,
                    "adaptive_exposure_exposure": 16_000,
                    "adaptive_exposure_max_exposure": 16_000,
                    "adaptive_exposure_shutter_exposure": 180,
                    "adaptive_exposure_max_shutter_exposure": 180,
                    "adaptive_exposure_firmware_low_light_active": True,
                    "adaptive_exposure_firmware_exposure": 800,
                    "adaptive_exposure_firmware_shutter_exposure": 330,
                    "adaptive_exposure_decision": "endpoint",
                    "adaptive_exposure_write_in_flight": False,
                    "unrecognized_private_field": "Private Person",
                },
                "detector_signal": {
                    "enabled": False,
                    "usable": True,
                },
                "capture_health": {
                    "capture": {"current_2s": 30.0, "current_30s": 30.0},
                    "capture_freshness": {
                        "current_delivered_fps": 30.0,
                        "current_unique_fps": 30.0,
                        "repeat_ratio": 0.0,
                        "max_repeat_run": 0,
                    },
                    "latest_frame_age_ms": 19.0,
                    "reader_restarts": 0,
                    "camera_reconnects": 0,
                    "ring_no_free_slots": 0,
                    "scheduler_state": "healthy",
                },
            },
        },
        "enrollment": {"identities": ["Private Person"]},
        "passage": {
            "enabled": True,
            "worker": {"state": "running", "queue_depth": 0, "dropped_batches": 2,
                       "compute_ms": {"p95_30s": 6.2}, "private": "Private Person"},
            "fusion_counts": {
                "dual_corroborated": 4,
                "sc_dropped": 1,
                "private": "Private Person",
            },
            "mode": "pilot",
            "candidate_id": "candidate-private-but-nonidentity",
            "occupancy": {"named": ["Private Person"]},
        },
    }


def test_health_record_is_useful_and_excludes_identity_data() -> None:
    status = _status(published_at_ns=9_500_000_000)

    record = build_health_record(
        status,
        wall_time=datetime(2026, 8, 6, 5, 0, tzinfo=timezone.utc),
        monotonic_ns=10_000_000_000,
        collector_pid=99,
    )

    serialized = json.dumps(record)
    assert "Private Person" not in serialized
    assert record["status"] == {
        "availability": "fresh",
        "source_error": None,
        "age_seconds": 0.5,
    }
    assert record["engine"]["pid"] == 4321
    assert record["engine"]["run_id"] == "run-123"
    assert record["engine"]["config_sha256"] == "config-sha"
    assert record["streams"]["B"]["source_frame_index"] == 42
    assert record["pipeline"]["stages_ms"]["face_inference"]["current_2s"] == 10.2
    assert record["pipeline"]["publication_max_ms"] == {"status": 11.5, "attendance": None, "gallery": 3544.0}
    assert record["pipeline"]["publication_max_ms_30s"] == {"status": 4.2, "attendance": None, "gallery": 88.5}
    assert record["pipeline"]["batch_cycle_max_ms_30s"] == 24.5
    assert record["pipeline"]["face_queue"] == {
        "pending": 2,
        "approved_for_id": 1,
        "pad_status_counts": {"live": 42, "ambiguous": 18, "spoof": 1},
    }
    gallery = record["pipeline"]["face_gallery"]
    assert gallery["captured"] == 7
    assert gallery["lifecycle_refresh_at"] == 12345.5
    assert gallery["lifecycle_refresh_ms"] == 3478.0
    assert gallery["skipped_quality"] == 12
    assert gallery["skipped_capacity"] is None
    assert gallery["quality_rejections"] == {
        "A": {"Low sharpness": 9, "Too bright": 5}, "B": {"Small native face": 4},
    }
    assert record["pipeline"]["combined_processed_fps_2s"] == 57.0
    assert record["pipeline"]["detector_p50_ms_30s"] == 14.5
    assert record["pipeline"]["detector_p95_ms_30s"] == 18.0
    assert record["pipeline"]["passage_enabled"] is True
    assert record["pipeline"]["passage_worker"]["compute_ms"]["p95_30s"] == 6.2
    assert record["pipeline"]["passage_worker"]["dropped_batches"] == 2
    assert record["pipeline"]["passage_worker"]["fusion_counts"] == {
        "dual_corroborated": 4,
        "sc_dropped": 1,
    }
    assert record["resources"]["oc3_count"] == 18
    assert record["resources"]["board_power_w"] == 11.25
    assert record["resources"]["performance_oc3_fallback_mhz"] == 816
    assert record["streams"]["A"]["ring_no_free_slots"] == 0
    assert record["streams"]["A"]["detector_signal_enabled"] is True
    assert record["streams"]["A"]["detector_signal_usable"] is False
    assert record["streams"]["A"]["detector_signal_luma"] == 19.5
    assert record["streams"]["A"]["detector_signal_contrast"] == 10.2
    assert record["streams"]["B"]["detector_signal_enabled"] is False
    assert record["streams"]["B"]["detector_signal_usable"] is True
    exposure = record["streams"]["B"]["exposure"]
    assert exposure["measured_luma"] == 38.0
    assert exposure["target_luma"] == 233.0
    assert exposure["exposure"] == exposure["max_exposure"] == 16_000
    assert exposure["shutter_exposure"] == exposure["max_shutter_exposure"] == 180
    assert exposure["firmware_low_light_active"] is True
    assert exposure["firmware_shutter_exposure"] == 330
    assert exposure["decision"] == "endpoint"
    assert exposure["write_in_flight"] is False
    assert set(record) == {
        "schema_version",
        "record_type",
        "recorded_at_utc",
        "collector_pid",
        "status",
        "engine",
        "pipeline",
        "resources",
        "streams",
    }


def test_health_record_marks_stale_and_unavailable_status() -> None:
    stale = build_health_record(
        _status(published_at_ns=1_000_000_000),
        monotonic_ns=10_000_000_000,
        collector_pid=1,
    )
    unavailable = build_health_record(
        None,
        source_error="missing",
        collector_pid=1,
    )

    assert stale["status"]["availability"] == "stale"
    assert stale["status"]["age_seconds"] == 9.0
    assert unavailable["status"] == {
        "availability": "unavailable",
        "source_error": "missing",
        "age_seconds": None,
    }
    assert "engine" not in unavailable


def test_read_status_document_classifies_failures(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    assert read_status_document(path) == (None, "missing")

    path.write_text("not json", encoding="utf-8")
    assert read_status_document(path) == (None, "invalid_json")

    path.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")
    assert read_status_document(path) == (None, "unsupported_schema")


def test_rotating_writer_keeps_bounded_parseable_jsonl(tmp_path: Path) -> None:
    import gzip

    path = tmp_path / "engine-health.jsonl"
    writer = RotatingJsonlWriter(path, max_bytes=180, backup_count=2)
    legacy = tmp_path / "engine-health.jsonl.1"
    legacy.write_text('{"legacy":true}\n', encoding="utf-8")

    for index in range(20):
        writer.write({"index": index, "payload": "x" * 25})

    files = sorted(tmp_path.glob("engine-health.jsonl*"))
    assert {item.name for item in files} == {
        "engine-health.jsonl",
        "engine-health.jsonl.1.gz",
        "engine-health.jsonl.2.gz",
    }
    assert all(item.stat().st_size <= 180 for item in files)
    records = []
    for item in files:
        text = (
            gzip.decompress(item.read_bytes()).decode("utf-8")
            if item.suffix == ".gz"
            else item.read_text(encoding="utf-8")
        )
        records.extend(json.loads(line) for line in text.splitlines())
    assert records
    assert max(record["index"] for record in records) == 19
