import time
import io
from types import SimpleNamespace

import numpy as np

from jetson.deploy import soak as module


def test_process_snapshot_reads_same_stat_fields_without_globbing(monkeypatch):
    values = ["R"] + ["0"] * 20
    values[11], values[12], values[19] = "15", "25", "123"
    stat = "17 (camera (reader)) " + " ".join(values)

    class Entries:
        def __enter__(self):
            return iter([SimpleNamespace(name="17", path="/proc/17"),
                         SimpleNamespace(name="notes", path="/proc/notes")])

        def __exit__(self, *_args):
            return False

    with monkeypatch.context() as patch:
        patch.setattr(module.os, "scandir", lambda path: Entries())
        patch.setattr("builtins.open", lambda path: io.StringIO(stat))
        assert module._process_cpu_snapshot() == {17: ("camera (reader)", 40, 123, 0)}


def test_cpu_interval_excludes_restarted_and_new_processes(monkeypatch):
    monkeypatch.setattr(module.os, "sysconf", lambda _: 100, raising=False)
    before = {10: ("engine", 1000, 1, 1), 11: ("reused_pid", 900, 2, 1)}
    after = {
        1: ("systemd", 0, 10, 0),
        10: ("engine", 1150, 1, 1),
        11: ("replacement", 1000, 3, 1),
        12: ("new", 500, 4, 1),
    }
    assert module._process_cpu_delta(before, after, 2) == [
        {
            "pid": 10,
            "ppid": 1,
            "process": "engine",
            "parent_process": "systemd",
            "cpu_percent_one_core": 75.0,
        }
    ]


def test_boolean_expectation_gate_supports_passage_expectations():
    assert module._boolean_expectation_gate([True, True], "enabled") is True
    assert module._boolean_expectation_gate([True, False], "enabled") is False
    assert module._boolean_expectation_gate([False, False], "disabled") is True
    assert module._boolean_expectation_gate([False, True], "disabled") is False
    assert module._boolean_expectation_gate([], "enabled") is False
    assert module._boolean_expectation_gate([], "ignore") is True


def test_passage_worker_gate_requires_lossless_progressing_evidence():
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




def test_stress_recorder_encodes_owned_readonly_ipc_snapshots(tmp_path, monkeypatch):
    from pipeline.production.recording.ipc import RecordingStreamWriter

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
