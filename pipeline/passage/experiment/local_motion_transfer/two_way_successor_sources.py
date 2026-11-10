"""Freeze new, unseen crowd streams for the post-failure refit test.

Reuse the already frozen two-way generator and renderer. Only the physical
routes, timing and reservation are new. The failed eight-family gate is now
consumed training evidence, never reused as the independent decision gate.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.local_motion_transfer import (
    stress_sources as stress, two_way_sources as base,
)


CASES = (
    (2026114301, "entry", "exit", 280., "second_retreat"),
    (2026114303, "exit", "entry", 720., "second_retreat"),
    (2026114305, "entry", "entry", 650., "both_retreat"),
    (2026114307, "exit", "exit", 1550., "second_retreat"),
    (2026114309, "entry", "exit", -450., "both_retreat"),
    (2026114311, "exit", "entry", 370., "second_retreat"),
)


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("reserved crowd plan must not be overwritten")
    cases = []
    for seed, first, second, delta, control in CASES:
        case = dict(seed=seed, name=f"two-way-next-{seed}",
                    first_direction=first, second_direction=second,
                    delta_ms=delta, control=control, split="holdout")
        arms = base._arms(case)
        positive = stress._crossings(arms["positive"])
        negative = stress._crossings(arms["control"])
        expected = [] if control == "both_retreat" else [first]
        if (sorted(direction for direction, _ in positive) != sorted((first, second))
            or [direction for direction, _ in negative] != expected):
            raise AssertionError("reserved physical route or control is invalid")
        start = min(t for _, t in positive) - 1900.
        end = max(t for _, t in positive) + 2200.
        if start < 0 or end > 7500.:
            raise AssertionError("reserved source exceeds safe render clock")
        cases.append({**case, "start_world_ms": round(start, 6),
                      "end_world_ms": round(end, 6),
                      "positive_directions": [first, second],
                      "control_directions": expected})
    deps = {
        name: base.digest(base.ROOT / name) for name in (
            "pipeline/passage/experiment/local_motion_transfer/two_way_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    result = dict(kind="independent_two_way_physical_source_plan_v1",
                  cases=cases, dependencies=deps, camera_fps=base.FPS,
                  size=list(base.SIZE),
                  training_or_threshold_selection_allowed=False,
                  evaluation="Independent crowd-refit event gate: at least 14/16 TP and zero FP, settled physical actor-time events only",
                  predeclared_synthetic_gate=dict(min_tp=14, max_fp=0),
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    frozen = freeze(args.freeze)
    print(f"frozen {len(frozen['cases'])} unseen physical crowd pairs")


if __name__ == "__main__":
    main()
