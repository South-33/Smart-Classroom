"""Freeze new goal-walk event routes before broadening RGB-motion training.

The scored 20261127 novel routes are now consumed training evidence. These
six new routes are strictly reserved for a single evaluation of the expanded
training mixture; model architecture and event threshold remain unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.passage.experiment.local_motion_transfer import stress_sources as stress


ROOT = Path(__file__).resolve().parents[4]
CASES = (
    (2026112901, 2.04, 1.69, 1980.0, "retreat"),
    (2026112903, 2.76, 1.56, 1740.0, "exit"),
    (2026112905, 2.44, 1.93, 2270.0, "retreat"),
    (2026112907, 2.73, 1.82, 1860.0, "exit"),
    (2026112909, 2.25, 1.88, 1620.0, "retreat"),
    (2026112911, 2.62, 1.61, 2080.0, "exit"),
)


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("route-lift reserved source exists")
    cases = []
    for seed, x, height, before, control in CASES:
        case = dict(seed=seed, name=f"motion-route-lift-{seed}",
                    x_m=x, height_m=height, window_before_ms=before,
                    control=control, split="holdout")
        pair = stress._arms(case)
        positive = stress._crossings(pair["positive"])
        negative = stress._crossings(pair["control"])
        if len(positive) != 1 or positive[0][0] != "entry" or (
            [direction for direction, _ in negative] !=
            (["exit"] if control == "exit" else [])
        ):
            raise AssertionError("reserved physical direction invalid")
        crossing = positive[0][1]
        if crossing - before < 0 or crossing + 1900.0 >= stress.END_MS:
            raise AssertionError("reserved source window exceeds physical clock")
        cases.append({**case,
                      "crossing_world_ms": round(crossing, 6),
                      "start_world_ms": round(crossing - before, 6),
                      "end_world_ms": round(crossing + 1900.0, 6)})
    deps = {
        relative: stress._sha(ROOT / relative)
        for relative in (
            "pipeline/passage/experiment/local_motion_transfer/route_lift_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    result = dict(kind="local_rgb_independent_route_stress_freeze_v1",
                  cases=cases, dependencies=deps, camera_fps=stress.FPS,
                  size=list(stress.SIZE),
                  selection="Six independent future-freeze physical goal-walk entry/control pairs; three retreats and three real exits; source time and person scale vary",
                  model_selection_allowed=False,
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    print(f"frozen {len(freeze(args.freeze)['cases'])} reserved route-lift pairs")


if __name__ == "__main__":
    main()
