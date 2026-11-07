from __future__ import annotations

import json
import os

import pytest

from pipeline.passage.training import resource_policy


def test_training_cli_refuses_jetson_before_building_examples(tmp_path, monkeypatch, capsys) -> None:
    from pipeline.passage.training import scene_crossing

    monkeypatch.setattr(scene_crossing, "is_jetson", lambda: True)
    monkeypatch.setattr(scene_crossing, "build_examples", lambda **_: pytest.fail("started training"))
    with pytest.raises(SystemExit) as error:
        scene_crossing.main(["--checkpoint", str(tmp_path / "candidate.pt")])
    assert error.value.code == 2
    assert "development laptop" in capsys.readouterr().err


def test_heavy_job_lock_rejects_concurrent_passage_job(tmp_path) -> None:
    with resource_policy.exclusive_heavy_job(tmp_path, action="train"):
        lock_path = tmp_path / ".codex" / "passage-heavy-job.lock"
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
        assert payload["pid"] == os.getpid()
        with pytest.raises(RuntimeError, match="another heavy Passage job"):
            with resource_policy.exclusive_heavy_job(tmp_path, action="bench"):
                pass
    assert not lock_path.exists()


def test_heavy_job_lock_recovers_stale_pid(tmp_path, monkeypatch) -> None:
    lock_path = tmp_path / ".codex" / "passage-heavy-job.lock"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text('{"pid": 99999999, "action": "train"}', encoding="utf-8")
    monkeypatch.setattr(resource_policy, "_pid_is_alive", lambda _pid: False)
    with resource_policy.exclusive_heavy_job(tmp_path, action="bench"):
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
        assert payload["pid"] == os.getpid()
