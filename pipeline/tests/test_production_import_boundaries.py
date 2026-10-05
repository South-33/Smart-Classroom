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


def test_runtime_bottom_contact_does_not_restore_historical_position_gate() -> None:
    from smartcampus.runtime.doorway import touches_bottom

    far_inside = (100, 500, 300, 800)
    assert not touches_bottom(far_inside, 1000)

    assert touches_bottom((100, 950, 450, 1000), 1000)
    assert touches_bottom((600, 500, 900, 1000), 1000)
    assert touches_bottom((50, 500, 350, 1000), 1000)
