from __future__ import annotations

import json
import os

import pytest

from smartcampus.passage.training import resource_policy


def test_recommended_workers_respects_cpu_and_memory(monkeypatch) -> None:
    monkeypatch.setattr(resource_policy.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(resource_policy, "_total_memory_bytes", lambda: 16 * (1 << 30))
    assert resource_policy.recommended_dataset_workers() == 2

    monkeypatch.setattr(resource_policy.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(resource_policy, "_total_memory_bytes", lambda: 64 * (1 << 30))
    assert resource_policy.recommended_dataset_workers() == 4


def test_default_dataset_workers_preserves_explicit_override(monkeypatch) -> None:
    monkeypatch.setattr(resource_policy, "recommended_dataset_workers", lambda: 2)
    assert resource_policy.with_default_dataset_workers(["--epochs", "1"]) == [
        "--epochs",
        "1",
        "--dataset-workers",
        "2",
    ]
    assert resource_policy.with_default_dataset_workers(
        ["--dataset-workers", "1", "--epochs", "1"]
    ) == ["--dataset-workers", "1", "--epochs", "1"]


def test_environment_defaults_do_not_override_user_choices(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    resource_policy.configure_development_environment()
    assert os.environ["OMP_NUM_THREADS"] == "3"
    assert os.environ["MKL_NUM_THREADS"] == "1"


def test_heavy_job_lock_rejects_concurrent_passage_job(tmp_path) -> None:
    with resource_policy.exclusive_heavy_job(tmp_path, action="train"):
        lock_path = tmp_path / "output" / "passage" / ".heavy-job.lock"
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
        assert payload["pid"] == os.getpid()
        with pytest.raises(RuntimeError, match="another heavy Passage job"):
            with resource_policy.exclusive_heavy_job(tmp_path, action="bench"):
                pass
    assert not lock_path.exists()


def test_heavy_job_lock_recovers_stale_pid(tmp_path, monkeypatch) -> None:
    lock_path = tmp_path / "output" / "passage" / ".heavy-job.lock"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text('{"pid": 99999999, "action": "train"}', encoding="utf-8")
    monkeypatch.setattr(resource_policy, "_pid_is_alive", lambda _pid: False)
    with resource_policy.exclusive_heavy_job(tmp_path, action="bench"):
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
        assert payload["pid"] == os.getpid()


def test_pid_liveness_probe_accepts_current_process_without_signalling_it() -> None:
    assert resource_policy._pid_is_alive(os.getpid()) is True


def test_benchmark_audit_can_run_during_a_heavy_job(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace
    from smartcampus.passage.training import __main__ as cli

    calls = []
    monkeypatch.setattr(cli, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli, "import_module", lambda *args, **kwargs: SimpleNamespace(main=calls.append))
    with resource_policy.exclusive_heavy_job(tmp_path, action="train"):
        cli.main(["bench", "--audit"])
    assert calls == [["--audit"]]
