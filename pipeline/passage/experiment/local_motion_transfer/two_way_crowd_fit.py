"""Test whether existing compact RGB-motion heads can learn crowded transfers.

Fit on already consumed camera-local sources only. The separately frozen
six-family crowd cohort is named by plan digest but never opened for fitting.
This is a training-distribution bet, not a larger network or threshold search.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.experiment.local_motion_transfer import (
    exit_head, motion_tape, temporal_net,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
MODEL_DIR = Path(__file__).resolve().parent
CROWD_SOURCE = RECEIPTS / "local-motion-two-way-source-freeze-20261110.json"
CROWD_TAPE = CACHE / "two-way-motion-v1"
EXPECTED_CROWD_SHA256 = "68ca84f79ab58812ffbc2d96a1c78e8325f8455ad8bac3a8eabc34c0dc9fea6f"
CROWD_REPEAT = 4

OLD_TAPES = (
    ("anonymous-silhouette-source-freeze-20261109.json", "old-train"),
    ("anonymous-silhouette-source-freeze-20261109.json", "old-consumed"),
    ("local-motion-physical-source-freeze-20261109.json", "new-train"),
    ("local-motion-physical-source-freeze-20261109.json", "new-holdout"),
    ("local-motion-ood-source-freeze-20261109.json", "stress-flow-v1"),
    ("local-motion-route-lift-source-freeze-20261109.json", "route-lift-flow-v1"),
)


def _crowd_scenes() -> list[temporal_net.Scene]:
    if motion_tape.digest(CROWD_SOURCE) != EXPECTED_CROWD_SHA256:
        raise AssertionError("consumed crowd source revision changed")
    source = json.loads(CROWD_SOURCE.read_text(encoding="utf-8"))
    tape_file = CROWD_TAPE / "manifest.json"
    tape = json.loads(tape_file.read_text(encoding="utf-8"))
    if (tape["source_sha256"] != EXPECTED_CROWD_SHA256
        or tape["feature_code_sha256"] != motion_tape.digest(Path(motion_tape.__file__))):
        raise AssertionError("consumed crowd tape changed")
    groups = {g["name"]: g for g in source["groups"]}
    expected = {(name, arm) for name in groups for arm in ("positive", "control")}
    seen = set()
    scenes = []
    for record in tape["records"]:
        key = record["family"], record["arm"]
        if key not in expected or key in seen:
            raise ValueError("duplicate or unknown crowded training scene")
        seen.add(key)
        arm = groups[key[0]]["arms"][key[1]]
        file = CROWD_TAPE / record["file"]
        if (motion_tape.digest(file) != record["sha256"]
            or arm["frames_sha256"] != record["rgb_sha256"]):
            raise AssertionError("crowded training pixels do not match sealed source")
        with np.load(file, allow_pickle=False) as data:
            flow = data["flow"]
        if len(flow) != arm["source_frames"]:
            raise ValueError("crowded training source clock is incomplete")
        truth = arm["truth_events"]
        windows, times, entry_targets = temporal_net.make_windows(flow, arm["fps"], truth)
        scenes.append(temporal_net.Scene(key[0], key[1], EXPECTED_CROWD_SHA256,
                                         "train_consumed", arm["fps"], truth,
                                         windows, times, entry_targets))
    if seen != expected or len(groups) != 8 or len(scenes) != 16:
        raise ValueError("complete consumed crowded positive/control pairs required")
    return scenes


def fit(reserved_plan: Path, output_stem: Path) -> dict:
    paths = {direction: output_stem.with_name(f"{output_stem.name}-{direction}.pt")
             for direction in ("entry", "exit")}
    if any(path.exists() or path.with_suffix(".json").exists() for path in paths.values()):
        raise FileExistsError("frozen crowd weights may not be overwritten")
    plan = json.loads(reserved_plan.read_text(encoding="utf-8"))
    if (plan.get("kind") != "independent_two_way_physical_source_plan_v1" or
        plan.get("training_or_threshold_selection_allowed") is not False or
        len(plan["cases"]) != 6):
        raise ValueError("six independent reserved crowd families required")
    old = temporal_net.load_scenes([(RECEIPTS / s, CACHE / c) for s, c in OLD_TAPES])
    if len(old) != 64:
        raise ValueError("consumed single-event training families incomplete")
    crowd = _crowd_scenes()
    # The new multi-actor scenes are only 16/80 unique examples; emphasize them
    # without discarding the broad preexisting positive/control preservation set.
    pairs = old + crowd * CROWD_REPEAT
    print(f"training {len(pairs)} consumed scenes, {len(crowd)} four-actor scenes repeated {CROWD_REPEAT}x", flush=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    originals = {
        "entry": json.loads((MODEL_DIR / "route-lift-v3.json").read_text()),
        "exit": json.loads((MODEL_DIR / "exit-head-v1.json").read_text()),
    }
    result = dict(kind="frozen_crowd_refit_motion_heads_v1",
                  reserved_plan_sha256=motion_tape.digest(reserved_plan),
                  consumed_crowd_source_sha256=EXPECTED_CROWD_SHA256,
                  old_tape_manifest_sha256s=sorted(motion_tape.digest(CACHE / c / "manifest.json")
                                                    for _, c in OLD_TAPES),
                  crowded_tape_manifest_sha256=motion_tape.digest(CROWD_TAPE / "manifest.json"),
                  fit_code_sha256=motion_tape.digest(Path(__file__)),
                  architecture_sha256=motion_tape.digest(Path(temporal_net.__file__)),
                  training_scenes=len(pairs), crowd_repeat=CROWD_REPEAT,
                  selected_thresholds=dict(entry=originals["entry"]["threshold"],
                                           exit=originals["exit"]["selected_threshold"]),
                  model_sha256s={}, holdout_opened=False,
                  production_action="none_keep_P065")
    for direction, path in paths.items():
        labeled = (pairs if direction == "entry"
                   else [replace(s, targets=exit_head.exit_targets(s.times, s.truth))
                         for s in pairs])
        print(f"fitting {direction} physical event head", flush=True)
        model = temporal_net.train(labeled, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({key: val.detach().cpu() for key, val in model.state_dict().items()}, path)
        result["model_sha256s"][direction] = motion_tape.digest(path)
        print(f"frozen {direction}: {result['model_sha256s'][direction]}", flush=True)
    metadata = output_stem.with_suffix(".json")
    if metadata.exists():
        raise FileExistsError("crowd fit metadata already exists")
    metadata.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved-plan", required=True, type=Path)
    parser.add_argument("--output-stem", required=True, type=Path)
    args = parser.parse_args()
    result = fit(args.reserved_plan, args.output_stem)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
