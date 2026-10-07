from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest


from pipeline.production.detection.build import _current, _export_engine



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
