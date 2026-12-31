from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.recording.continuity import RecordingContinuityLedger
from pipeline.recording.policy import AutomaticRecordingPolicy
from pipeline.recording.recorder import AutomaticRecorder, RecordingRetention


def _t(offset_seconds: float) -> datetime:
    return datetime(2026, 12, 29, 0, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=offset_seconds)


def test_startup_classifies_power_outage_clean_reboot_intentional_restart_and_crash(tmp_path: Path) -> None:
    log_path = tmp_path / "continuity.jsonl"
    state_path = tmp_path / "continuity_state.json"

    # 1. Power outage / hard reboot: boot_id changed without clean shutdown
    ledger = RecordingContinuityLedger(log_path=log_path, state_path=state_path, boot_id="boot-1")
    ledger.record_startup(now=_t(0))
    ledger._save_state(clean_shutdown=False, now=_t(60), session_id="sess-1")

    ledger_after_power = RecordingContinuityLedger(log_path=log_path, state_path=state_path, boot_id="boot-2")
    event = ledger_after_power.record_startup(now=_t(180))
    assert event is not None
    assert event["cause"] == "power_outage_or_hard_reboot"
    assert event["severity"] == "expected_infra"
    assert event["duration_seconds"] == pytest.approx(120.0, abs=0.1)

    # 2. Clean reboot: clean shutdown then new boot_id
    ledger_after_power.record_shutdown(now=_t(200), session_id="sess-2")
    ledger_after_reboot = RecordingContinuityLedger(log_path=log_path, state_path=state_path, boot_id="boot-3")
    event = ledger_after_reboot.record_startup(now=_t(245))
    assert event is not None
    assert event["cause"] == "clean_reboot"
    assert event["severity"] == "expected_ops"

    # 3. Intentional recorder restart: clean shutdown, same boot_id
    ledger_after_reboot.record_shutdown(now=_t(300), session_id="sess-3")
    ledger_after_restart = RecordingContinuityLedger(log_path=log_path, state_path=state_path, boot_id="boot-3")
    event = ledger_after_restart.record_startup(now=_t(304.5))
    assert event is not None
    assert event["cause"] == "intentional_recorder_restart"
    assert event["severity"] == "expected_ops"

    # 4. Unexpected recorder crash: no clean shutdown, same boot_id
    ledger_after_restart._save_state(clean_shutdown=False, now=_t(350), session_id="sess-4")
    ledger_after_crash = RecordingContinuityLedger(log_path=log_path, state_path=state_path, boot_id="boot-3")
    event = ledger_after_crash.record_startup(now=_t(362))
    assert event is not None
    assert event["cause"] == "recorder_unexpected_exit"
    assert event["severity"] == "bug"


def test_continuity_ledger_rotates_and_gzips_bounded_history(tmp_path: Path) -> None:
    log_path = tmp_path / "continuity.jsonl"
    state_path = tmp_path / "continuity_state.json"
    ledger = RecordingContinuityLedger(
        log_path=log_path,
        state_path=state_path,
        max_bytes=512,
        backup_count=2,
        boot_id="boot-x",
    )
    for idx in range(60):
        ledger.record_session_issues(
            session_id=f"20261229_010000_session_{idx:04d}",
            written_pairs=100,
            dropped_pairs=idx + 1,
            coverage_gaps=[],
            error="queue_full",
        )
    files = sorted(tmp_path.glob("continuity.jsonl*"))
    names = {f.name for f in files}
    assert "continuity.jsonl" in names
    assert "continuity.jsonl.1.gz" in names
    assert "continuity.jsonl.2.gz" in names
    assert "continuity.jsonl.3.gz" not in names
    gz_lines = gzip.decompress((tmp_path / "continuity.jsonl.1.gz").read_bytes()).decode("utf-8").splitlines()
    assert gz_lines and json.loads(gz_lines[0])["severity"] == "bug"


def test_flush_pending_does_not_retry_storm_when_writer_queue_is_full(tmp_path: Path) -> None:
    policy = AutomaticRecordingPolicy(
        root=tmp_path / "data",
        background_fps=2.0,
        event_fps=15.0,
    )
    recorder = AutomaticRecorder(policy)
    recorder.continuity = RecordingContinuityLedger(
        log_path=tmp_path / "continuity.jsonl",
        state_path=tmp_path / "continuity_state.json",
        boot_id="boot-test",
    )
    submit_calls = 0

    class FullWriter:
        def submit(self, _a, _b, *, tracks=None, timeout=0.0):
            nonlocal submit_calls
            submit_calls += 1
            return False

    class DummyPreview:
        def __init__(self, arr: np.ndarray, idx: int) -> None:
            self.frame = arr
            self.frame_index = idx
            self.metadata = {}

        def for_writer(self):
            return self

    recorder.recorder = FullWriter()
    recorder._last_health = SimpleNamespace(allowed=True, reasons=(), degraded=False)
    recorder._service_mode = lambda *_args, **_kwargs: None
    recorder._effective_fps = 2.0
    recorder._next_write_at = 100.0

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    for i in range(10):
        t = 100.0 + i * (1.0 / 15.0)
        recorder._pending_pairs.append(
            (
                t,
                DummyPreview(frame, i),
                DummyPreview(frame, i),
                {},
                False,
                15.0,
            )
        )

    recorder._flush_pending(102.0, drain=True)
    # At 2 FPS over 10 samples spanning 0.6s, only 2 cadence slots should hit submit(),
    # never all 10 (which was the retry-storm bug when _next_write_at failed to advance).
    assert submit_calls == 2


def test_retention_incremental_manifest_cache_reuses_unchanged_manifests(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    session_dir = root / "20261229_010000_abcd1234"
    session_dir.mkdir(parents=True)
    manifest_path = session_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "session_id": "20261229_010000_abcd1234",
                "state": "complete",
                "started_at": "2026-12-29T01:00:00+00:00",
                "ended_at": "2026-12-29T01:01:00+00:00",
                "metadata": {
                    "automatic": True,
                    "recording_mode": "background",
                    "retention_class": "background",
                },
            }
        ),
        encoding="utf-8",
    )
    policy = AutomaticRecordingPolicy(root=root)
    retention = RecordingRetention(policy)

    first = retention._scan_session_record(session_dir, now_unix=1_800_000_000.0)
    assert first is not None
    assert len(retention._manifest_cache) == 1

    # Second scan with unchanged stat must hit cache without re-reading manifest.json
    original_read_text = Path.read_text
    reads = 0

    def counting_read(self: Path, *args, **kwargs):
        nonlocal reads
        if self.name == "manifest.json":
            reads += 1
        return original_read_text(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "read_text", counting_read)
        second = retention._scan_session_record(session_dir, now_unix=1_800_000_000.0)
    assert second is not None
    assert reads == 0


def test_single_camera_offline_placeholder_renders_clean_frame(tmp_path: Path) -> None:
    from pipeline.recording.publish import RecordingPublisher

    publisher = RecordingPublisher(
        ("A", "B"),
        ipc_dir=tmp_path,
        max_width=320,
        max_height=180,
    )
    try:
        placeholder = publisher._unavailable_frame((1920, 1080), "camera_offline")
        assert placeholder.shape == (180, 320, 3)
        assert placeholder.dtype == np.uint8
        # Non-zero pixels confirm the "CAMERA OFFLINE" label rendered on the black frame.
        assert int(placeholder.max()) > 0
    finally:
        publisher.close()


def test_startup_recovery_and_preroll_skip_completed_history(tmp_path: Path) -> None:
    from pipeline.recording.recorder import (
        RECORDING_COMPLETE_MARKER,
        recover_interrupted_sessions,
    )

    root = tmp_path / "recordings"
    for idx in range(5):
        session_dir = root / f"20261229_010{idx}00_abcd000{idx}"
        session_dir.mkdir(parents=True)
        (session_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "session_id": session_dir.name,
                    "state": "complete",
                    "started_at": f"2026-12-29T01:0{idx}:00+00:00",
                    "ended_at": f"2026-12-29T01:0{idx + 1}:00+00:00",
                    "metadata": {
                        "automatic": True,
                        "recording_mode": "background",
                        "retention_class": "background",
                    },
                }
            ),
            encoding="utf-8",
        )
        (session_dir / RECORDING_COMPLETE_MARKER).touch()

    original_read_text = Path.read_text
    manifest_reads: list[str] = []

    def counting_read(self: Path, *args, **kwargs):
        if self.name == "manifest.json":
            manifest_reads.append(self.parent.name)
        return original_read_text(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "read_text", counting_read)
        assert recover_interrupted_sessions(root) == 0
        # Completed sessions with .complete sentinel must not be parsed on startup.
        assert manifest_reads == []

        recorder = AutomaticRecorder(AutomaticRecordingPolicy(root=root, pre_roll_chunks=1))
        recorder._restore_pre_roll_history()
        assert len(recorder._background_history) == 1
        assert recorder._background_history[0].name == "20261229_010400_abcd0004"
        # Reverse-scanning stops after finding the 1 newest background chunk.
        assert manifest_reads == ["20261229_010400_abcd0004"]


def test_observe_cameras_ignores_engine_restart_and_logs_real_disconnect(tmp_path: Path) -> None:
    log_path = tmp_path / "continuity.jsonl"
    state_path = tmp_path / "continuity_state.json"
    ledger = RecordingContinuityLedger(log_path=log_path, state_path=state_path, boot_id="boot-1")

    down_streams = {
        "A": {"capture_health": {"camera_connection_state": "connected", "scheduler_state": "down"}},
        "B": {"capture_health": {"camera_connection_state": "connected", "scheduler_state": "down"}},
    }
    healthy_streams = {
        "A": {"capture_health": {"camera_connection_state": "connected", "scheduler_state": "healthy"}},
        "B": {"capture_health": {"camera_connection_state": "connected", "scheduler_state": "healthy"}},
    }

    # Engine stopping/starting must never be logged as hardware camera outages.
    ledger.observe_cameras({"state": "starting", "streams": down_streams}, now=_t(0))
    ledger.observe_cameras(None, now=_t(5))
    ledger.observe_cameras({"state": "running", "streams": healthy_streams}, now=_t(15))
    assert not log_path.exists()

    # A real disconnect while state=="running" must still be logged as hardware.
    b_disconnected = {
        "A": healthy_streams["A"],
        "B": {
            "capture_health": {
                "camera_connection_state": "reconnecting",
                "scheduler_state": "down",
                "camera_last_error": "usb_timeout",
            }
        },
    }
    ledger.observe_cameras({"state": "running", "streams": b_disconnected}, now=_t(20))
    ledger.observe_cameras({"state": "running", "streams": healthy_streams}, now=_t(28.5))

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["event"] == "camera_outage"
    assert events[0]["severity"] == "hardware"
    assert events[0]["camera"] == "B"
    assert events[0]["duration_seconds"] == pytest.approx(8.5, abs=0.05)
    assert events[0]["error"] == "usb_timeout"


def test_intra_session_gap_attributes_mid_session_camera_disconnect(tmp_path: Path) -> None:
    log_path = tmp_path / "continuity.jsonl"
    state_path = tmp_path / "continuity_state.json"
    ledger = RecordingContinuityLedger(log_path=log_path, state_path=state_path, boot_id="boot-1")

    healthy_streams = {
        "A": {"capture_health": {"camera_connection_state": "connected", "scheduler_state": "healthy"}},
        "B": {"capture_health": {"camera_connection_state": "connected", "scheduler_state": "healthy"}},
    }
    a_down = {
        "A": {"capture_health": {"camera_connection_state": "reconnecting", "scheduler_state": "down"}},
        "B": healthy_streams["B"],
    }
    # Camera disconnects mid-session and recovers BEFORE the session closes.
    ledger.observe_cameras({"state": "running", "streams": a_down}, now=_t(10))
    ledger.observe_cameras({"state": "running", "streams": healthy_streams}, now=_t(14))
    ledger.record_session_issues(
        session_id="20261231_140000_abcd1234",
        written_pairs=56,
        dropped_pairs=0,
        coverage_gaps=[{"duration_seconds": 4.0}],
    )
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    gap_events = [e for e in events if e["event"] == "intra_session_gap"]
    assert len(gap_events) == 1
    assert gap_events[0]["cause"] == "camera_disconnect"
    assert gap_events[0]["severity"] == "hardware"
