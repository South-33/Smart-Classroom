from __future__ import annotations

import json
from pathlib import Path


from pipeline.production.detection.build import _current



ROOT = Path(__file__).resolve().parents[3]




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
