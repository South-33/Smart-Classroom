import importlib.util
from pathlib import Path
import time

import numpy as np


def test_cpu_interval_excludes_restarted_and_new_processes(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "services" / "soak.py"
    spec = importlib.util.spec_from_file_location("jetson_soak", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.os, "sysconf", lambda _: 100, raising=False)
    before = {10: ("engine", 1000, 1), 11: ("reused_pid", 900, 2)}
    after = {10: ("engine", 1150, 1), 11: ("replacement", 1000, 3), 12: ("new", 500, 4)}
    assert module._process_cpu_delta(before, after, 2) == [
        {"pid": 10, "process": "engine", "cpu_percent_one_core": 75.0}
    ]


def test_boolean_expectation_gate_supports_passage_expectations():
    path = Path(__file__).resolve().parents[1] / "services" / "soak.py"
    spec = importlib.util.spec_from_file_location("jetson_soak_expectation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._boolean_expectation_gate([True, True], "enabled") is True
    assert module._boolean_expectation_gate([True, False], "enabled") is False
    assert module._boolean_expectation_gate([False, False], "disabled") is True
    assert module._boolean_expectation_gate([False, True], "disabled") is False
    assert module._boolean_expectation_gate([], "enabled") is False
    assert module._boolean_expectation_gate([], "ignore") is True


def test_passage_worker_gate_requires_lossless_progressing_evidence():
    path = Path(__file__).resolve().parents[1] / "services" / "soak.py"
    spec = importlib.util.spec_from_file_location("jetson_soak_worker_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    kwargs = {
        "required": True,
        "enabled_samples": [True, True],
        "worker_sample_count": 2,
        "worker_states": ["running", "running"],
        "worker_errors": [],
        "dropped_batches": [0, 0],
        "queue_depths": [0, 1],
        "queue_capacities": [8, 8],
        "submitted_batches": [100, 130],
        "processed_batches": [100, 129],
    }
    assert module._passage_worker_gate(**kwargs) is True
    assert module._passage_worker_gate(**(kwargs | {"dropped_batches": [3, 3]})) is True

    assert module._passage_worker_gate(
        **(kwargs | {"dropped_batches": [0, 1]})
    ) is False
    assert module._passage_worker_gate(
        **(kwargs | {"queue_depths": [0, 8]})
    ) is False
    assert module._passage_worker_gate(
        **(kwargs | {"processed_batches": [100, 100]})
    ) is False
    assert module._passage_worker_gate(
        **(kwargs | {"required": False, "enabled_samples": []})
    ) is True


def test_soak_source_reports_scene_load_context():
    path = Path(__file__).resolve().parents[1] / "services" / "soak.py"
    source = path.read_text(encoding="utf-8")

    assert '"detection_count", "tracker_active_count", "pose_fresh_count"' in source
    assert '"scene_load_p50_30s"' in source


def test_stress_recorder_encodes_owned_readonly_ipc_snapshots(tmp_path, monkeypatch):
    from smartcampus.runtime.recording_ipc import RecordingStreamWriter

    path = Path(__file__).resolve().parents[1] / "services" / "soak.py"
    spec = importlib.util.spec_from_file_location("jetson_soak_recording", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.os, "setpriority", lambda *_: None, raising=False)
    monkeypatch.setattr(module.os, "PRIO_PROCESS", 0, raising=False)
    writers = [RecordingStreamWriter(slot, ipc_dir=tmp_path, max_width=64, max_height=48) for slot in ("A", "B")]
    try:
        for writer in writers:
            writer.publish(np.full((48, 64, 3), 127, np.uint8), frame_index=1, captured_at_ns=time.monotonic_ns(), metadata={})
        with module._recording_stress(tmp_path, 15) as report:
            deadline = time.monotonic() + 2
            while report["submitted_pairs"] == 0 and report["error"] is None and time.monotonic() < deadline:
                time.sleep(0.01)
        assert report["written_pairs"] == 1
        assert report["dropped_pairs"] == 0
        assert report["error"] is None
    finally:
        for writer in writers:
            writer.close()
