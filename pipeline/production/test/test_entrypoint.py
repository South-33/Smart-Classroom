"""Camera spawn must not import the engine's model stack."""

import json
import os
from pathlib import Path
import subprocess
import sys


from pipeline.production.config import load_production_config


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


def test_live_entrypoint_accepts_a_compatible_model_without_a_filename_gate(tmp_path: Path) -> None:
    payload = json.loads((ROOT / "pipeline/production/config.json").read_text())
    payload["model"]["yolo_model"] = str(tmp_path / "another-detector.pt")
    payload["model"]["topdown_pose_model"] = str(tmp_path / "another-pose.pt")
    payload["preview"].update(fps=9, jpeg_quality=65)
    calibration = tmp_path / "pose-calibration.json"
    calibration.write_text("{}")
    payload["recognition"].update(
        pose_calibration_path=calibration.name,
        pose_max_calibration_disagreement_ratio=0.2,
    )
    payload["anti_spoof"].update(runtime="cpu", model_path="custom-pad.onnx", engine_path=None)
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(payload))
    selected = load_production_config(path)
    assert selected.app.model.yolo_model == str(tmp_path / "another-detector.pt")
    assert selected.app.model.topdown_pose_model == str(tmp_path / "another-pose.pt")
    assert selected.preview.fps == 9
    assert selected.preview.jpeg_quality == 65
    assert selected.recognition.pose_calibration_path == str(calibration)
    assert selected.recognition.pose_max_calibration_disagreement_ratio == 0.2
    assert selected.anti_spoof.model_path == str(tmp_path / "custom-pad.onnx")
    assert selected.anti_spoof.engine_path is None
