"""Test count-preserving settlement on newly frozen physical crossings.

The signed-flow weights and 0.95/0.95 thresholds are unchanged. Only the
per-direction refractory interval changes from 1400 ms to 400 ms; two-active
and two-quiet ticks are still required to settle a completed episode. This
cannot count simultaneous same-direction crossings within a single episode.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    fine_motion_gate, fine_motion_head, motion_tape, temporal_net, two_way_gate,
)


EXPECTED_PHYSICAL_PLAN_SHA256 = "3e6638d654cdf9dafdca7b4d47a624a89c19faefbedd033d66848409181333c9"
REFRACTORY_MS = 400.
DIRECTIONS = ("entry", "exit")


def settle_direction(times: np.ndarray, scores: np.ndarray, threshold: float,
                     fps: float, direction: str):
    """Causal pulse settlement, not track counting or cross-camera matching."""
    if (direction not in DIRECTIONS or len(times) != len(scores) or fps < 10):
        raise ValueError("invalid directional score stream")
    events = []
    active = quiet = 0
    last_active = None
    last_emitted = float("-inf")
    for tick, score in zip(times, scores, strict=True):
        if score >= threshold:
            active += 1
            quiet = 0
            last_active = float(tick)
            continue
        if not active:
            continue
        quiet += 1
        if quiet < temporal_net.MIN_QUIET_FRAMES:
            continue
        if (active >= temporal_net.MIN_ACTIVE_FRAMES
            and last_active - last_emitted > REFRACTORY_MS):
            events.append(dict(direction=direction,
                               timestamp_ms=round(last_active, 6),
                               emitted_ms=round(
                                   float(tick)+temporal_net.DECISION_DELAY_FRAMES*1000./fps,
                                   6)))
            last_emitted = last_active
        active = quiet = 0
        last_active = None
    return events


def settle_both(times: np.ndarray, entry: np.ndarray, exit: np.ndarray,
                fps: float, *, entry_threshold: float, exit_threshold: float):
    if len(entry) != len(exit):
        raise ValueError("paired directional score streams must be synchronized")
    events = settle_direction(times, entry, entry_threshold, fps, "entry")
    events += settle_direction(times, exit, exit_threshold, fps, "exit")
    return sorted(events, key=lambda row: (row["timestamp_ms"], row["direction"]))


def score(plan_path: Path, source_path: Path, coarse_dir: Path,
          fine_dir: Path, model_stem: Path, result_path: Path):
    if result_path.exists():
        raise FileExistsError("independent settlement result may not be overwritten")
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    if (sha256(raw_plan).hexdigest() != EXPECTED_PHYSICAL_PLAN_SHA256
        or plan.get("kind") != "independent_quiet_burst_physical_source_plan_v1"
        or len(plan["cases"]) != 6
        or plan.get("predeclared_gate") != dict(min_tp=14, max_fp=0)
        or plan.get("training_or_threshold_selection_allowed") is not False):
        raise ValueError("different or uncommitted independent physical settlement plan")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = fine_motion_gate._load_frozen(
        model_stem,
        fine_motion_head.RECEIPTS/"spatial-resolution-independent-plan-20261110.json",
        device)
    if {direction: model["threshold"] for direction, model in models.items()} != {
        "entry": .95, "exit": .95,
    }:
        raise ValueError("the spatial model thresholds changed after first independent gate")
    raw_source = source_path.read_bytes()
    source = json.loads(raw_source)
    if (source.get("kind") != "synthetic_doorway_flow_source_freeze_v1"
        or source.get("source_render_plan_sha256") != sha256(raw_plan).hexdigest()
        or {g["name"] for g in source["groups"]} != {c["name"] for c in plan["cases"]}
        or any(g["split"] != "holdout" for g in source["groups"])):
        raise ValueError("physical RGB does not match precommitted paired source")
    meta_coarse = json.loads((coarse_dir/"manifest.json").read_text(encoding="utf-8"))
    meta_fine = json.loads((fine_dir/"manifest.json").read_text(encoding="utf-8"))
    if (meta_coarse.get("source_sha256") != sha256(raw_source).hexdigest()
        or meta_coarse.get("feature_code_sha256") != motion_tape.digest(Path(motion_tape.__file__))
        or meta_coarse.get("split") != "holdout"
        or meta_fine.get("source_sha256") != meta_coarse["source_sha256"]
        or meta_fine.get("original_tape_manifest_sha256") != motion_tape.digest(coarse_dir/"manifest.json")):
        raise ValueError("fine and original flow not bound to sealed RGB")
    scenes = fine_motion_head.read_fine_scenes(source_path, coarse_dir, fine_dir)
    if len(scenes) != 12 or sum(len(s.truth) for s in scenes) != 16:
        raise ValueError("all six complete paired physical sources required")
    rows = []
    for scene in scenes:
        predicted = {direction: fine_motion_head.predict(model["model"], scene, device)
                     for direction, model in models.items()}
        thresholds = {direction: model["threshold"] for direction, model in models.items()}
        control = two_way_gate.settled_two_way_events(
            scene.times, predicted["entry"], predicted["exit"], scene.fps,
            entry_threshold=thresholds["entry"], exit_threshold=thresholds["exit"])
        candidate = settle_both(
            scene.times, predicted["entry"], predicted["exit"], scene.fps,
            entry_threshold=thresholds["entry"], exit_threshold=thresholds["exit"])
        rows.append(dict(family=scene.family, arm=scene.arm, physical_truth=scene.truth,
                         times_ms=[round(float(t), 6) for t in scene.times],
                         entry_scores=[round(float(v), 6) for v in predicted["entry"]],
                         exit_scores=[round(float(v), 6) for v in predicted["exit"]],
                         candidate=dict(events=candidate, credit=credit_events(candidate, scene.truth)),
                         old_settlement=dict(events=control, credit=credit_events(control, scene.truth))))
        print(f"{scene.family}/{scene.arm} new={rows[-1]['candidate']['credit']['tp']}/"
              f"{rows[-1]['candidate']['credit']['fp']}/{rows[-1]['candidate']['credit']['fn']} "
              f"old={rows[-1]['old_settlement']['credit']['tp']}/"
              f"{rows[-1]['old_settlement']['credit']['fp']}/{rows[-1]['old_settlement']['credit']['fn']}",
              flush=True)
    counts = {who: {metric: sum(row[who]["credit"][metric] for row in rows)
                    for metric in ("tp", "fp", "fn")}
              for who in ("candidate", "old_settlement")}
    report = dict(kind="frozen_short_refractory_spatial_physical_event_gate_v1",
                  plan_sha256=sha256(raw_plan).hexdigest(),
                  source_sha256=sha256(raw_source).hexdigest(),
                  old_flow_manifest_sha256=motion_tape.digest(coarse_dir/"manifest.json"),
                  fine_flow_manifest_sha256=motion_tape.digest(fine_dir/"manifest.json"),
                  settlement_code_sha256=motion_tape.digest(Path(__file__)),
                  fine_model_sha256s={direction: m["model_sha256"] for direction,m in models.items()},
                  fixed_thresholds={direction: m["threshold"] for direction,m in models.items()},
                  new_refractory_ms=REFRACTORY_MS,
                  original_refractory_ms=temporal_net.REFRACTORY_MS,
                  min_active_frames=temporal_net.MIN_ACTIVE_FRAMES,
                  min_quiet_frames=temporal_net.MIN_QUIET_FRAMES,
                  counts=counts, predeclared_synthetic_gate=plan["predeclared_gate"],
                  gate_passed=(counts["candidate"]["tp"] >= 14 and counts["candidate"]["fp"] == 0),
                  model_selection_allowed=False, real_school_accuracy_claim_allowed=False,
                  production_action="none_keep_P065", rows=rows)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n",encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--coarse-tape", type=Path, required=True)
    parser.add_argument("--fine-tape", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.plan, args.source, args.coarse_tape, args.fine_tape,
                   args.model_stem, args.result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"},
                     sort_keys=True))


if __name__ == "__main__":
    main()
