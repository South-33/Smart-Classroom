"""Freeze the Sep-6 controlled-real plan with full-rate capture safeguards.

V1 relied on the automatic recorder entering event mode early enough to retain
the full doorway trajectory at 15 FPS. A pre-capture cadence stress showed that
V20 is not generally reliable when an entire crossing is reduced to the normal
2 FPS background cadence. V2 therefore keeps the same candidate, truth script,
and acceptance thresholds while requiring the existing recorder to run its
background path at 15 FPS for the supervised capture.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any


DEFAULT_SOURCE = Path(
    "output/experiments/passage_research/sep06_controlled_real_acceptance_v1_plan.json"
)
DEFAULT_OUTPUT = Path(
    "output/experiments/passage_research/sep06_controlled_real_acceptance_v2_plan.json"
)


def build_plan(source: dict[str, Any]) -> dict[str, Any]:
    plan = deepcopy(source)
    plan["plan_id"] = "sep06_controlled_real_acceptance_v2"
    plan["purpose"] = (
        "fresh installed-camera acceptance of frozen V20 with deliberate coverage of easy "
        "entries, exits, crowded alternatives, and noncrossings; the existing automatic "
        "recorder is temporarily held at 15 FPS so acceptance is independent of production "
        "passage-trigger timing"
    )
    precondition = dict(plan.get("capture_precondition") or {})
    precondition.pop("event_rate_expected_fps", None)
    precondition.update(
        {
            "minimum_saved_fps": 15.0,
            "full_rate_before_first_bout": True,
            "full_rate_until_after_last_bout": True,
        }
    )
    plan["capture_precondition"] = precondition
    plan["capture_rate_safety"] = {
        "reason": (
            "pre-capture Sep-4 V20 cadence stress retained only 1/6 crossings when every "
            "replay unit was thinned to 2 FPS; the two known easy entries still survived "
            "when only pre/through-crossing context was 2 FPS, but acceptance must not "
            "depend on production trigger timing"
        ),
        "recorder": "existing smartcampus-recorder.service",
        "temporary_environment_overrides": {
            "SMARTCAMPUS_RECORDING_BACKGROUND_FPS": "15",
            "SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS": "3600",
        },
        "event_fps_unchanged": 15.0,
        "setup_tool": (
            "pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 start"
        ),
        "restore_tool": (
            "pipeline/validation/experiments/passage_research/controlled_capture_recorder.ps1 stop"
        ),
        "acceptance_rule": (
            "every truth anchor/negative target session must report target_fps >= 15; "
            "otherwise the holdout is invalid and must not be scored"
        ),
    }
    plan["stop_rule"] = (
        "start the full-rate recorder safeguard before bout 1, capture all 12 bouts regardless "
        "of recorder/candidate outcome, then restore the recorder only after bout 12 is safely "
        "closed; do not stop after a success or failure"
    )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8-sig"))
    plan = build_plan(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
