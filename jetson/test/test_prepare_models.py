from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from jetson.deploy.prepare_models import migrate_legacy_model_sources


def _selected(root: Path, *, pad_enabled: bool = True):
    return SimpleNamespace(
        raw={
            "model": {
                "yolo_model": "detection/models/yolo26n.pt",
                "topdown_pose_model": "pose/models/yolo26n-pose.pt",
                "adaface_model_path": "recognition/models/adaface_ir101_webface12m.pt",
            },
            "anti_spoof": {
                "model_path": "recognition/models/minifasnetv2.onnx",
            },
        },
        app=SimpleNamespace(
            model=SimpleNamespace(
                yolo_model=str(root / "pipeline/production/detection/models/yolo26n.pt"),
                topdown_pose_model=str(
                    root / "pipeline/production/pose/models/yolo26n-pose.pt"
                ),
                adaface_model_path=str(
                    root
                    / "pipeline/production/recognition/models/adaface_ir101_webface12m.pt"
                ),
            )
        ),
        anti_spoof=SimpleNamespace(
            enabled=pad_enabled,
            model_path=str(
                root / "pipeline/production/recognition/models/minifasnetv2.onnx"
            ),
        ),
    )


def test_legacy_selected_model_sources_migrate_once_without_removing_sources(
    tmp_path: Path,
) -> None:
    legacy = {
        "pipeline/src/smartcampus/person/models/yolo26n.pt": b"detect",
        "pipeline/src/smartcampus/person/models/yolo26n-pose.pt": b"pose",
        "pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt": b"face",
        "pipeline/src/smartcampus/face/models/minifasnetv2.onnx": b"pad",
    }
    for relative, payload in legacy.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    config = tmp_path / "pipeline/production/config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("{}", encoding="utf-8")
    migrated = migrate_legacy_model_sources(
        _selected(tmp_path), config_path=config, repo_root=tmp_path
    )

    assert {path.relative_to(tmp_path).as_posix() for path in migrated} == {
        "pipeline/production/detection/models/yolo26n.pt",
        "pipeline/production/pose/models/yolo26n-pose.pt",
        "pipeline/production/recognition/models/adaface_ir101_webface12m.pt",
        "pipeline/production/recognition/models/minifasnetv2.onnx",
    }
    assert (tmp_path / "pipeline/production/detection/models/yolo26n.pt").read_bytes() == b"detect"
    assert (tmp_path / "pipeline/production/pose/models/yolo26n-pose.pt").read_bytes() == b"pose"
    assert (
        tmp_path / "pipeline/production/recognition/models/adaface_ir101_webface12m.pt"
    ).read_bytes() == b"face"
    assert (
        tmp_path / "pipeline/production/recognition/models/minifasnetv2.onnx"
    ).read_bytes() == b"pad"
    assert all((tmp_path / relative).is_file() for relative in legacy)
    assert migrate_legacy_model_sources(
        _selected(tmp_path), config_path=config, repo_root=tmp_path
    ) == []


def test_legacy_migration_never_overwrites_current_target(tmp_path: Path) -> None:
    legacy = tmp_path / "pipeline/src/smartcampus/person/models/yolo26n.pt"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b"legacy")
    current = tmp_path / "pipeline/production/detection/models/yolo26n.pt"
    current.parent.mkdir(parents=True, exist_ok=True)
    current.write_bytes(b"current")

    config = tmp_path / "pipeline/production/config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("{}", encoding="utf-8")
    migrated = migrate_legacy_model_sources(
        _selected(tmp_path), config_path=config, repo_root=tmp_path
    )

    assert current.read_bytes() == b"current"
    assert current not in migrated


def test_disabled_pad_source_is_not_migrated(tmp_path: Path) -> None:
    legacy = tmp_path / "pipeline/src/smartcampus/face/models/minifasnetv2.onnx"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b"pad")

    config = tmp_path / "pipeline/production/config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("{}", encoding="utf-8")
    migrated = migrate_legacy_model_sources(
        _selected(tmp_path, pad_enabled=False), config_path=config, repo_root=tmp_path
    )

    assert migrated == []
    assert not (
        tmp_path / "pipeline/production/recognition/models/minifasnetv2.onnx"
    ).exists()
