"""Fit the frozen 12x16 flow head with newly varied *physical* RGB worlds.

Compared to the edge-camera model, the architecture, thresholds, causal
windows and settlement stay unchanged. New training input comes only from
eight preselected synthetic physical families, with four complete physical
families (both arms) reserved from all optimizer steps. This is development
and does not qualify real school accuracy.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, edge_camera_gate, exit_head,
    fine_motion_head as fine, geometry_adaptive_fit as previous,
    motion_tape, viewpoint_diversity_sources as diversity,
)


ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
SOURCE = diversity.SOURCE
PLAN = diversity.PLAN
SEED = 20261251
EPOCHS = 32
LR = .00024
BATCH = 48
OLD_GATE = {"min_tp": 112, "max_fp": 1}
DEVELOPMENT_GATE = {"min_tp": 8, "max_fp": 0}
GEO_REPEAT = 2
EDGE_REPEAT = 3
NEW_REPEAT = 5


def split_source() -> tuple[list, list]:
    plan = json.loads(PLAN.read_bytes())
    source = json.loads(SOURCE.read_bytes())
    if (plan.get("kind") != "physically_varied_training_and_development_plan_v1"
        or source.get("kind") != "synthetic_doorway_flow_source_freeze_v1"
        or source.get("source_render_plan_sha256") != motion_tape.digest(PLAN)
        or plan.get("required_development_gate") != DEVELOPMENT_GATE
        or plan.get("original_preservation_gate") != OLD_GATE
        or len(source["groups"]) != 12):
        raise ValueError("precommitted physical source or evaluation gate changed")
    intended = {case["name"]: case for case in plan["cases"]}
    for group in source["groups"]:
        case = intended[group["name"]]
        split = "train" if case["split"] == "train" else "holdout"
        if group["split"] != split:
            raise ValueError("physical family was reassigned after preselection")
    train = fine.read_fine_scenes(
        SOURCE, CACHE / "viewpoint-diversity-8x8-train-v1",
        CACHE / "viewpoint-diversity-12x16-train-v1")
    dev = fine.read_fine_scenes(
        SOURCE, CACHE / "viewpoint-diversity-8x8-holdout-v1",
        CACHE / "viewpoint-diversity-12x16-holdout-v1")
    if (len(train), len(dev),
        sum(len(scene.truth) for scene in train),
        sum(len(scene.truth) for scene in dev)) != (16, 8, 20, 10):
        raise ValueError("unexpected physical family coverage or crossing truths")
    if {scene.family for scene in train} & {scene.family for scene in dev}:
        raise ValueError("optimizer and withheld physical worlds overlap")
    return train, dev


def passes(scores: dict, gate: dict) -> bool:
    return scores["tp"] >= gate["min_tp"] and scores["fp"] <= gate["max_fp"]


def fit(stem: Path, result_path: Path) -> dict:
    weights = {d: stem.with_name(f"{stem.name}-{d}.pt")
               for d in ("entry", "exit")}
    if result_path.exists() or any(path.exists() for path in weights.values()):
        raise FileExistsError("do not overwrite a physical development trial")
    old, geometry, edge, dependencies = edge_camera_fit.load_consumed()
    train, dev = split_source()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predecessor, _, _ = edge_camera_gate._frozen_candidate(
        edge_camera_fit.FUTURE_PLAN, device)
    training = [(s, previous.selected_window_indices(s, entire=False))
                for s in old]
    for scenes, repeat in ((geometry, GEO_REPEAT), (edge, EDGE_REPEAT),
                           (train, NEW_REPEAT)):
        for scene in scenes:
            indices = previous.selected_window_indices(scene, entire=True)
            training.extend([(scene, indices)] * repeat)
    x = torch.from_numpy(np.concatenate([s.window[idx] for s, idx in training]))
    print("training", len(old), "original,", len(geometry),
          "geometry,", len(edge), "camera-edge and", len(train),
          "new physical scenes; withheld", len(dev), "new scenes;",
          len(x), "causal windows", flush=True)
    models, last_losses = {}, {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        net = fine.FineMotionNet().to(device)
        net.load_state_dict(predecessor[direction].state_dict())
        y = torch.from_numpy(np.concatenate([
            (scene.targets if direction == "entry"
             else exit_head.exit_targets(scene.times, scene.truth))[indices]
            for scene, indices in training
        ]))
        positive = float(y.sum())
        if not 0 < positive < len(y):
            raise ValueError("invalid positive and negative window composition")
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(min(8., (len(y) - positive) / positive),
                                    device=device))
        optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            net.train()
            for ix in torch.randperm(len(x)).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(net(x[ix].to(device)), y[ix].to(device))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
            if (epoch+1) % 8 == 0:
                print(direction, "epoch", epoch+1,
                      "last loss", round(float(loss.detach()), 5), flush=True)
        models[direction] = net.eval()
        last_losses[direction] = round(float(loss.detach()), 6)
    baseline = dict(old=previous.count_events(old, predecessor, device),
                    development=previous.count_events(dev, predecessor, device))
    scored = dict(old=previous.count_events(old, models, device),
                  development=previous.count_events(dev, models, device))
    accepted = passes(scored["old"], OLD_GATE) and passes(
        scored["development"], DEVELOPMENT_GATE)
    for direction, path in weights.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in
                    models[direction].state_dict().items()}, path)
    report = dict(
        kind="physically_varied_camera_geometry_flow_development_v1",
        code_sha256=motion_tape.digest(Path(__file__)),
        source_plan_sha256=motion_tape.digest(PLAN),
        source_sha256=motion_tape.digest(SOURCE),
        model_sha256={d: motion_tape.digest(path) for d, path in weights.items()},
        source_dependencies=dependencies,
        train_geometry_families=sorted({s.family for s in geometry}),
        train_camera_edge_families=sorted({s.family for s in edge}),
        new_train_families=sorted({s.family for s in train}),
        new_held_families=sorted({s.family for s in dev}),
        seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH,
        original_scene_count=len(old),
        new_train_truths=sum(len(s.truth) for s in train),
        new_dev_truths=sum(len(s.truth) for s in dev),
        selected_windows=len(x),
        repeats={"geometry": GEO_REPEAT, "edge": EDGE_REPEAT,
                 "new": NEW_REPEAT},
        baseline=baseline, candidate=scored,
        original_gate=OLD_GATE, development_gate=DEVELOPMENT_GATE,
        development_passed=accepted, last_losses=last_losses,
        threshold_entry=.95, threshold_exit=.95, refractory_ms=400.,
        no_real_training=True, independent_qualification=False,
        production_action="none_keep_P065",
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n",
                           encoding="utf-8", newline="\n")
    print("physical variation development", scored,
          "edge predecessor", baseline, "passed", accepted, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    args = parser.parse_args()
    fit(args.model_stem, args.result)
