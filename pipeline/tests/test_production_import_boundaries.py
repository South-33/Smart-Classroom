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


def test_runtime_doorway_recording_policy_matches_historical_contract() -> None:
    from smartcampus.passage.logic import recording_doorway_relevant as historical
    from smartcampus.runtime.doorway import recording_doorway_relevant as production

    cases = (
        ("inside", (100, 350, 450, 1000), (1000, 1000), False),
        ("inside", (100, 500, 300, 800), (1000, 1000), True),
        ("outside", (600, 500, 900, 1000), (1000, 1000), False),
        ("outside", (50, 500, 350, 1000), (1000, 1000), False),
        ("outside", (600, 600, 900, 900), (1000, 1000), False),
        ("unknown", (0, 0, 100, 100), (1000, 1000), False),
        ("inside", (0, 0, 100, 100), (0, 1000), False),
    )
    for role, bbox, frame_size, has_pose in cases:
        assert production(role, bbox, frame_size, has_pose=has_pose) == historical(
            role,
            bbox,
            frame_size,
            has_pose=has_pose,
        )
