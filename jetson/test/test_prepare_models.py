from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from jetson.deploy import prepare_models


def _selected(tmp_path: Path, *, pad_enabled: bool = True):
    names = ("detect.pt", "pose.pt", "face.pt", "pad.onnx")
    paths = [str(tmp_path / name) for name in names]
    return SimpleNamespace(
        app=SimpleNamespace(model=SimpleNamespace(
            yolo_model=paths[0],
            yolo_engine_path=str(tmp_path / "detect.engine"),
            detector_max_side=640,
            topdown_pose_model=paths[1],
            topdown_pose_engine_path=str(tmp_path / "pose.engine"),
            topdown_pose_input=(384, 640),
            adaface_model_path=paths[2],
            adaface_engine_path=str(tmp_path / "face.engine"),
        )),
        anti_spoof=SimpleNamespace(
            enabled=pad_enabled,
            runtime="tensorrt",
            model_path=paths[3],
            engine_path=str(tmp_path / "pad.engine"),
        ),
    )


@pytest.mark.parametrize("pad_enabled", [True, False])
def test_prepare_builds_selected_models_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pad_enabled: bool,
) -> None:
    selected = _selected(tmp_path, pad_enabled=pad_enabled)
    paths = [tmp_path / name for name in ("detect.pt", "pose.pt", "face.pt", "pad.onnx")]
    for path in paths[:(4 if pad_enabled else 3)]:
        path.write_bytes(b"selected source")
    selected_configs = []
    calls = []

    def read_config(config_path):
        selected_configs.append(config_path)
        return selected

    def launch(command, *, check):
        assert check is True
        calls.append(command)

    monkeypatch.setattr(prepare_models, "check_production_config", read_config)
    monkeypatch.setattr(prepare_models.subprocess, "run", launch)
    config = tmp_path / "config.json"
    prepare_models.prepare(config, force=True)

    assert selected_configs == [config.resolve()]
    assert [command[2] for command in calls] == [
        "pipeline.production.detection.build",
        "pipeline.production.detection.build",
        "pipeline.production.recognition.build_adaface",
        *(["pipeline.production.recognition.build_pad"] if pad_enabled else []),
    ]
    assert [command[command.index("--model") + 1] for command in calls] == [
        str(path) for path in paths[:(4 if pad_enabled else 3)]
    ]
    assert all(command[-1] == "--force" for command in calls)


def test_prepare_rejects_missing_source_before_starting_any_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _selected(tmp_path)
    for name in ("detect.pt", "pose.pt", "pad.onnx"):
        (tmp_path / name).write_bytes(b"selected source")
    monkeypatch.setattr(prepare_models, "check_production_config", lambda _: selected)
    calls = []
    monkeypatch.setattr(prepare_models.subprocess, "run", lambda *args, **kwargs: calls.append(args))

    with pytest.raises(FileNotFoundError, match="face.pt"):
        prepare_models.prepare(tmp_path / "config.json")
    assert calls == []
