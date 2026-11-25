from pathlib import Path
import os
import json

from pipeline.passage.benchmark import experiment_preflight as preflight


def test_python_files_deduplicates_helper_and_directory(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text("value = 1\n", encoding="utf-8")
    nested = tmp_path / "nested.py"
    nested.write_text("value = 2\n", encoding="utf-8")

    files = preflight._python_files([helper, tmp_path])

    assert files == [helper.resolve(), nested.resolve()]


def test_missing_lock_is_safe(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(preflight, "LOCK", tmp_path / "missing.lock")
    status = preflight._lock_status()
    assert status["present"] is False
    assert status["valid"] is True


def test_current_process_lock_is_live_without_sending_signal(monkeypatch, tmp_path: Path) -> None:
    lock = tmp_path / "live.lock"
    lock.write_text(json.dumps({"pid": os.getpid(), "action": "test"}), encoding="utf-8")
    monkeypatch.setattr(preflight, "LOCK", lock)
    if os.name == "nt":
        def fail_signal(*_args):
            raise AssertionError("Windows liveness check must not send a signal")
        monkeypatch.setattr(os, "kill", fail_signal)
    status = preflight._lock_status()
    assert status["alive"] is True
    assert status["valid"] is False


def test_live_lock_short_circuits_expensive_checks(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text("value = 1\n", encoding="utf-8")
    test_file = tmp_path / "test_probe.py"
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    monkeypatch.setattr(
        preflight,
        "_lock_status",
        lambda: {
            "path": "lock",
            "present": True,
            "action": "other-passage-job",
            "pid": 123,
            "alive": True,
            "valid": False,
        },
    )

    def fail_run(_argv):
        raise AssertionError("lint/pytest should not run while a Passage job is live")

    monkeypatch.setattr(preflight, "_run", fail_run)
    result = preflight.preflight(helper=helper, tests=[test_file])

    assert result["valid"] is False
    assert result["lint"] is None
    assert result["pytest"] is None
    assert result["recommended_next"] == "follow_live_passage_job_before_preflight_or_launch"


def test_preflight_requires_committed_helper_by_default(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(preflight, "_lock_status", lambda: {"path": "lock", "present": False, "alive": False, "valid": True})
    monkeypatch.setattr(
        preflight,
        "verify_helper_preflight",
        lambda helper, require_committed=False: {
            "valid": False,
            "committed_helper": {"tracked": True, "clean_against_head": False, "valid": False},
        },
    )
    monkeypatch.setattr(preflight, "_run", lambda argv: {"argv": list(argv), "exit_code": 0, "output": "", "valid": True})

    result = preflight.preflight(helper=helper, tests=[])

    assert result["checks"]["helper_wiring_or_binding"] is False
    assert result["valid"] is False
