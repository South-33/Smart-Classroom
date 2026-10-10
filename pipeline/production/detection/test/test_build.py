from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest


from pipeline.production.detection.build import _current, _export_engine, _manifest



def test_engine_without_matching_manifest_is_rebuilt(tmp_path: Path) -> None:
    engine = tmp_path / "pose.engine"
    engine.write_bytes(b"engine")
    expected = {"task": "pose", "imgsz": 640, "batch": 1, "dynamic": False}

    assert _current(engine, expected) is False

    engine.with_suffix(".engine.json").write_text(
        json.dumps(expected),
        encoding="utf-8",
    )
    assert _current(engine, expected) is True


def test_yolo_manifest_binds_engine_to_build_device(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    fingerprint = {
        "platform_model": "Jetson test board",
        "cuda_device_name": "test-gpu",
        "cuda_compute_capability": [8, 7],
        "cuda_multiprocessor_count": 8,
    }
    monkeypatch.setattr(
        "pipeline.production.detection.build.build_device_fingerprint",
        lambda: fingerprint,
    )
    args = SimpleNamespace(task="detect", imgsz=640, batch=2, dynamic=True)

    manifest = _manifest(args, source)

    assert manifest["schema_version"] == 2
    assert manifest["build_device"] == fingerprint


@pytest.mark.parametrize("task", ["detect", "pose"])
def test_yolo_export_selects_compact_head_for_both_tasks(tmp_path, monkeypatch, task):
    import ultralytics
    source = tmp_path/"model.pt"
    source.write_bytes(b"source")
    exported = tmp_path/"model.engine"
    options = {}
    def export(**kwargs):
        options.update(kwargs)
        exported.write_bytes(b"built engine")
        return str(exported)
    monkeypatch.setattr(ultralytics,"YOLO",lambda *_,**__: SimpleNamespace(export=export))
    destination = tmp_path/"selected.engine"
    args = SimpleNamespace(task=task,model=str(source),output=str(destination),imgsz=640,batch=4,
                           dynamic=True,workspace=2,verbose=False,force=False)
    _export_engine(args)
    assert options["nms"] is False
    assert json.loads(destination.with_suffix(".engine.json").read_text())["nms"] is False


def test_yolo_export_cannot_overwrite_engine_beside_source_before_success(
    tmp_path, monkeypatch,
):
    import ultralytics

    source = tmp_path / "model.pt"
    source.write_bytes(b"source")
    active_engine = source.with_suffix(".engine")
    active_engine.write_bytes(b"active")

    class FakeYOLO:
        def __init__(self, path, **_kwargs):
            self.path = Path(path)

        def export(self, **_kwargs):
            self.path.with_suffix(".engine").write_bytes(b"candidate")
            raise RuntimeError("build interrupted")

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    args = SimpleNamespace(
        task="detect", model=str(source), output=str(active_engine), imgsz=640,
        batch=2, dynamic=True, workspace=2, verbose=False, force=True,
    )

    with pytest.raises(RuntimeError, match="interrupted"):
        _export_engine(args)
    assert active_engine.read_bytes() == b"active"
