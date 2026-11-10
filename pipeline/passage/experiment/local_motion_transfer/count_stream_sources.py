"""Reserve unseen close-interval physical streams for a count-capable motion head.

The committed two-way renderer supplies cameras, actors and physical geometry.
Neither previously scored crowd cohort is reused as independent evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.passage.experiment.local_motion_transfer import (
    stress_sources as stress, two_way_sources as base,
)


# Directions, separation and controls selected before fitting count evidence.
CASES = (
    (2026114501, "entry", "entry", 600., "second_retreat"),
    (2026114503, "exit", "exit", 680., "second_retreat"),
    (2026114505, "exit", "entry", 750., "second_retreat"),
    (2026114507, "entry", "exit", 550., "both_retreat"),
    (2026114509, "entry", "entry", 400., "both_retreat"),
    (2026114511, "exit", "entry", 1050., "second_retreat"),
    (2026114513, "entry", "entry", 1200., "second_retreat"),
    (2026114515, "exit", "exit", 450., "both_retreat"),
    (2026114517, "entry", "exit", -250., "second_retreat"),
    (2026114519, "exit", "entry", 280., "both_retreat"),
)


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("count-event reserved source plan is immutable")
    cases = []
    for seed, first, second, delta, control in CASES:
        case = dict(seed=seed, name=f"count-stream-{seed}",
                    first_direction=first, second_direction=second,
                    delta_ms=delta, control=control, split="holdout")
        arms = base._arms(case)
        positive = stress._crossings(arms["positive"])
        negative = stress._crossings(arms["control"])
        expected = [] if control == "both_retreat" else [first]
        if (sorted(direction for direction, _ in positive) != sorted((first, second))
            or [direction for direction, _ in negative] != expected):
            raise AssertionError("physical source/control direction differs")
        start = min(t for _, t in positive) - 1900.
        end = max(t for _, t in positive) + 2200.
        if start < 0 or end > 7500.:
            raise AssertionError("physical source window out of bounds")
        cases.append({**case, "start_world_ms": round(start, 6),
                      "end_world_ms": round(end, 6),
                      "positive_directions": [first, second],
                      "control_directions": expected})
    dependencies = {
        name: base.digest(base.ROOT / name) for name in (
            "pipeline/passage/experiment/local_motion_transfer/two_way_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    result = dict(kind="independent_two_way_physical_source_plan_v1",
                  cases=cases, dependencies=dependencies,
                  camera_fps=base.FPS, size=list(base.SIZE),
                  training_or_threshold_selection_allowed=False,
                  predeclared_synthetic_gate=dict(min_tp=25, max_fp=0),
                  evaluation="Full settled count-capable two-way events; 26 physical truths in 10 unseen pairs",
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    print(f"frozen {len(freeze(args.freeze)['cases'])} unseen count-stream pairs")


if __name__ == "__main__":
    main()
