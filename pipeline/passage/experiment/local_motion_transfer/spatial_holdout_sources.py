"""Reserve unseen quiet/burst RGB before any 12x16 model selection.

Reuse the existing source renderer, whose dependency hashes and per-actor
physical transfer truth are already checked. Never reuse the six consumed
quiet/burst pairs or choose cases after viewing model scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.passage.experiment.local_motion_transfer import (
    quiet_burst_sources as base, stress_sources as stress,
)


CASES = (
    (2026117201, "entry", "exit", 350., "second_retreat", "overlap"),
    (2026117203, "exit", "entry", 900., "both_retreat", "late"),
    (2026117205, "entry", "entry", 520., "second_retreat", "overlap"),
    (2026117207, "exit", "exit", 800., "second_retreat", "early"),
    (2026117209, "entry", "exit", -370., "both_retreat", "early"),
    (2026117211, "exit", "entry", 1200., "second_retreat", "late"),
)


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("the independent physical plan is immutable")
    cases = []
    for seed, first, second, delta, control, burst in CASES:
        item = dict(seed=seed, name=f"spatial-burst-{seed}",
                    first_direction=first, second_direction=second,
                    delta_ms=delta, control=control, burst=burst,
                    split="holdout", start_world_ms=0.,
                    end_world_ms=base.WORLD_END_MS,
                    positive_directions=[first, second],
                    control_directions=[] if control == "both_retreat" else [first])
        arms = base._arms(item)
        if (sorted(d for d, _ in stress._crossings(arms["positive"]))
                != sorted(item["positive_directions"]) or
            sorted(d for d, _ in stress._crossings(arms["control"]))
                != sorted(item["control_directions"])):
            raise AssertionError("physical positive/control arms do not match")
        cases.append(item)
    names = (
        "pipeline/passage/experiment/local_motion_transfer/quiet_burst_sources.py",
        "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
        "pipeline/passage/training/worlds.py",
        "pipeline/passage/training/rendered_observation.py",
        "pipeline/passage/training/rendered_observation_blender.py",
    )
    result = dict(kind="independent_quiet_burst_physical_source_plan_v1",
                  cases=cases, camera_fps=base.FPS, size=list(base.SIZE),
                  dependencies={name: base.digest(base.ROOT / name) for name in names},
                  predeclared_gate=dict(min_tp=14, max_fp=0),
                  training_or_threshold_selection_allowed=False,
                  evaluation="Full settled physical crossing events on all six untouched quiet/burst positive/control pairs; 16 actor-time truths",
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    print(f"reserved {len(freeze(args.freeze)['cases'])} independent paired worlds")


if __name__ == "__main__":
    main()
