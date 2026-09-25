"""Camera spawn must not import the engine's model stack."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from smartcampus.pipeline_contract import check_config_payload
from smartcampus.runtime.run import assert_canonical_production_config


ROOT = Path(__file__).resolve().parents[5]


def test_spawn_entrypoint_keeps_model_dependencies_out_of_capture() -> None:
    source = Path(__file__).resolve().parents[3]
    environment = {**os.environ, "PYTHONPATH": str(source)}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; "
            "runpy.run_module('smartcampus.runtime.run', run_name='__mp_main__'); "
            "import smartcampus.cameras.camera_reader_process; "
            "assert 'smartcampus.runtime.engine' not in sys.modules; "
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
    payload = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    payload["model"]["topdown_pose_backend"] = "rtmpose"
    path = tmp_path / "off-contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="topdown_pose_backend"):
        assert_canonical_production_config(path)


def test_live_entrypoint_accepts_tracked_production_config() -> None:
    assert_canonical_production_config(ROOT / "config.json")


def test_live_entrypoint_accepts_explicit_active_residual_qualification(
    tmp_path: Path,
) -> None:
    payload = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    payload["passage"].update(
        {
            "mode": "active_residual",
            "proposer_model_path": "models/passage-proposer.pt",
            "scorer_path": "models/passage-scorer.json",
            "qualification_only": True,
        }
    )
    path = tmp_path / "qualification.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert check_config_payload(payload)["canonical"] is False
    assert_canonical_production_config(path)


def test_live_entrypoint_qualification_does_not_mask_core_contract_drift(
    tmp_path: Path,
) -> None:
    payload = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    payload["model"]["topdown_pose_backend"] = "rtmpose"
    payload["passage"].update(
        {
            "mode": "active_residual",
            "proposer_model_path": "models/passage-proposer.pt",
            "scorer_path": "models/passage-scorer.json",
            "qualification_only": True,
        }
    )
    path = tmp_path / "off-contract-qualification.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="topdown_pose_backend"):
        assert_canonical_production_config(path)
