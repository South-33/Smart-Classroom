from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"


def test_live_engine_import_does_not_load_retired_optional_perception() -> None:
    script = """
import json
import sys
import smartcampus.runtime.engine

print(json.dumps(sorted(
    name for name in sys.modules
    if name.startswith('smartcampus.passage')
    or name == 'smartcampus.person.body_reid'
)))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == []


def test_runtime_doorway_recording_policy_does_not_restore_historical_pose_gate() -> None:
    from smartcampus.passage.logic import recording_doorway_relevant as historical
    from smartcampus.runtime.doorway import recording_doorway_relevant as production

    far_inside = (100, 500, 300, 800)
    frame_size = (1000, 1000)
    assert historical("inside", far_inside, frame_size, has_pose=True)
    assert not production("inside", far_inside, frame_size)

    assert production("inside", (100, 350, 450, 1000), frame_size)
    assert production("outside", (600, 500, 900, 1000), frame_size)
    assert not production("outside", (50, 500, 350, 1000), frame_size)
    assert not production("unknown", (0, 0, 100, 100), frame_size)
