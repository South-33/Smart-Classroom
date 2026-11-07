from __future__ import annotations

import json
import os
from pathlib import Path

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


def test_local_training_batch_profile_is_used(tmp_path: Path) -> None:
    profile = tmp_path / ".codex" / "passage-resource-profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps({"training_batch_size": 96}), encoding="utf-8"
    )
    assert resource_policy.with_default_training_batch_size(
        [], root=tmp_path
    ) == ["--batch-size", "96"]


def test_explicit_training_batch_wins_over_local_profile(tmp_path: Path) -> None:
    profile = tmp_path / ".codex" / "passage-resource-profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps({"training_batch_size": 96}), encoding="utf-8"
    )
    args = ["--batch-size", "8"]
    assert resource_policy.with_default_training_batch_size(
        args, root=tmp_path
    ) == args


def test_training_batch_environment_override_wins(tmp_path: Path, monkeypatch) -> None:
    profile = tmp_path / ".codex" / "passage-resource-profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps({"training_batch_size": 96}), encoding="utf-8"
    )
    monkeypatch.setenv("SMARTCAMPUS_PASSAGE_BATCH_SIZE", "32")
    assert resource_policy.recommended_training_batch_size(tmp_path) == 32


def test_local_training_batch_profile_accepts_windows_bom(tmp_path: Path) -> None:
    profile = tmp_path / ".codex" / "passage-resource-profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps({"training_batch_size": 96}), encoding="utf-8-sig"
    )
    assert resource_policy.recommended_training_batch_size(tmp_path) == 96
