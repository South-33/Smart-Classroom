"""Camera spawn must not import the engine's model stack."""

import os
from pathlib import Path
import subprocess
import sys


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
