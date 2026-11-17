from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.passage.benchmark import scientific_run


def _valid_guard() -> dict[str, object]:
    return {"valid": True, "expected_sha256": "a" * 64}


def test_scientific_run_refuses_existing_result_before_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = tmp_path / "result.json"
    result.write_text('{"decision":"already_done"}\n', encoding="utf-8")
    monkeypatch.setattr(scientific_run, "verify_freeze_helper", lambda *_args, **_kwargs: pytest.fail("guard opened"))
    with pytest.raises(FileExistsError, match="already exists"):
        scientific_run.run_scientific_command(
            root=tmp_path,
            action="demo-v1",
            helper=tmp_path / "probe.py",
            receipt=tmp_path / "freeze.json",
            result=result,
            command=["python", "-c", "pass"],
        )


def test_scientific_run_holds_lock_and_requires_durable_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper = tmp_path / "probe.py"
    receipt = tmp_path / "freeze.json"
    result = tmp_path / "result.json"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    receipt.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(scientific_run, "verify_freeze_helper", lambda *_args, **_kwargs: _valid_guard())

    def fake_run(argv, *, cwd, env, check):
        lock = tmp_path / ".codex" / "passage-heavy-job.lock"
        assert json.loads(lock.read_text(encoding="utf-8"))["action"] == "demo-v1"
        assert env["SMARTCAMPUS_PASSAGE_ALLOW_CONCURRENT"] == "1"
        result.write_text(json.dumps({"decision": "supported", "bindings": {"helper_sha256": "a" * 64}}) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(scientific_run.subprocess, "run", fake_run)
    payload = scientific_run.run_scientific_command(
        root=tmp_path,
        action="demo-v1",
        helper=helper,
        receipt=receipt,
        result=result,
        command=["python", "-m", "demo", "run"],
    )
    assert payload["decision"] == "supported"
    assert payload["valid"] is True
    assert not (tmp_path / ".codex" / "passage-heavy-job.lock").exists()


def test_scientific_run_rechecks_result_after_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper = tmp_path / "probe.py"
    receipt = tmp_path / "freeze.json"
    result = tmp_path / "result.json"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    receipt.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(scientific_run, "verify_freeze_helper", lambda *_args, **_kwargs: _valid_guard())

    class AppearingResultLock:
        def __enter__(self):
            result.write_text('{"decision":"other_launcher_finished"}\n', encoding="utf-8")
        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(scientific_run, "exclusive_heavy_job", lambda *_args, **_kwargs: AppearingResultLock())
    monkeypatch.setattr(scientific_run.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("child launched"))
    with pytest.raises(FileExistsError, match="appeared before launch"):
        scientific_run.run_scientific_command(
            root=tmp_path,
            action="demo-v1",
            helper=helper,
            receipt=receipt,
            result=result,
            command=["python", "-m", "demo", "run"],
        )
