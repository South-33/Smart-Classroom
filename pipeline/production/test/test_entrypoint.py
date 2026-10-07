"""Camera spawn must not import the engine's model stack."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pipeline.production.config import check_production_config


ROOT = Path(__file__).resolve().parents[3]


def test_spawn_entrypoint_keeps_model_dependencies_out_of_capture() -> None:
    source = Path(__file__).resolve().parents[3]
    environment = {**os.environ, "PYTHONPATH": str(source)}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; "
            "runpy.run_module('pipeline.production.run', run_name='__mp_main__'); "
            "import pipeline.production.cameras.camera_reader_process; "
            "assert 'pipeline.production.engine' not in sys.modules; "
            "assert 'torch' not in sys.modules; "
            "assert 'onnxruntime' not in sys.modules",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_live_entrypoint_rejects_off_contract_core_pipeline(tmp_path: Path) -> None:
    payload = json.loads((ROOT / "pipeline/production/config.json").read_text(encoding="utf-8"))
    payload["model"]["topdown_pose_backend"] = "rtmpose"
    path = tmp_path / "off-contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="topdown_pose_backend"):
        check_production_config(path)


def test_live_entrypoint_accepts_a_compatible_model_without_a_filename_gate(tmp_path: Path) -> None:
    payload = json.loads((ROOT / "pipeline/production/config.json").read_text())
    payload["model"]["yolo_model"] = str(tmp_path / "another-detector.pt")
    payload["model"]["topdown_pose_model"] = str(tmp_path / "another-pose.pt")
    payload["preview"].update(fps=9, jpeg_quality=65)
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(payload))
    selected = check_production_config(path)
    assert selected.app.model.yolo_model == str(tmp_path / "another-detector.pt")
    assert selected.app.model.topdown_pose_model == str(tmp_path / "another-pose.pt")
    assert selected.preview.fps == 9
    assert selected.preview.jpeg_quality == 65
