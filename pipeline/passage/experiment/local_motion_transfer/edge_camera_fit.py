"""Synthetic-only fit across source-bound original, geometry, and edge views.

No real RGB, real labels, or model probabilities enter fitting. The future
six-family physical synthetic gate stays unopened until this fixed development
gate is passed. The compact 12x16 inference architecture is unchanged.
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
    exit_head, fine_motion_head as fine,
    geometry_adaptive_fit as previous,
    geometry_adaptive_gate as frozen, motion_tape,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
MODEL_DIR = Path(__file__).resolve().parent
TRAIN_PLAN = RECEIPTS / "camera-edge-training-plan-20261110.json"
TRAIN_SOURCE = RECEIPTS / "camera-edge-training-source-20261110.json"
FUTURE_PLAN = RECEIPTS / "geometry-invariant-independent-plan-20261110.json"
FUTURE_SOURCE = RECEIPTS / "geometry-invariant-independent-source-20261110.json"
SEED = 20261193
EPOCHS = 40
LR = .0003
BATCH = 48
GEOMETRY_REPEAT = 2
EDGE_REPEAT = 5
DEVELOPMENT_GATE = dict(
    old=dict(min_tp=112, max_fp=1),
    geometry=dict(min_tp=18, max_fp=1),
    camera_edge=dict(min_tp=9, max_fp=1),
)


def load_consumed():
    old, first, existing_sources = previous.load_scenes()
    second_source = RECEIPTS / "geometry-adaptive-successor-source-20261110.json"
    second = fine.read_fine_scenes(
        second_source, CACHE / "geometry-adaptive-successor-8x8-v1",
        CACHE / "geometry-adaptive-successor-12x16-v1")
    if (len(old) != 124 or sum(len(s.truth) for s in old) != 118
        or len(first) != 8 or len(second) != 8
        or sum(len(s.truth) for s in [*first, *second]) != 20):
        raise ValueError("incomplete consumed original and geometry source")
    edge_plan = json.loads(TRAIN_PLAN.read_bytes())
    edge_source = json.loads(TRAIN_SOURCE.read_bytes())
    if (edge_plan.get("kind") != "synthetic_camera_edge_training_plan_v1"
        or len(edge_plan.get("cases", [])) != 4
        or edge_plan.get("expected_crossings") != 10
        or edge_source.get("source_render_plan_sha256") != motion_tape.digest(TRAIN_PLAN)
        or len(edge_source.get("groups", [])) != 4
        or any(g["split"] != "train" for g in edge_source["groups"])):
        raise ValueError("source-only camera-edge training plan is invalid")
    edge = fine.read_fine_scenes(
        TRAIN_SOURCE, CACHE / "camera-edge-8x8-v1", CACHE / "camera-edge-12x16-v1")
    if len(edge) != 8 or sum(len(s.truth) for s in edge) != 10:
        raise ValueError("all four camera-edge physical training pairs are required")
    dependencies = [*existing_sources]
    for source, name in (
        (second_source, "geometry-adaptive-successor-12x16-v1"),
        (TRAIN_SOURCE, "camera-edge-12x16-v1"),
    ):
        dependencies.append(dict(
            source=source.name, source_sha256=motion_tape.digest(source),
            spatial_manifest_sha256=motion_tape.digest(CACHE / name / "manifest.json")))
    return old, [*first, *second], edge, dependencies


def passing(count: dict, gate: dict) -> bool:
    return count["tp"] >= gate["min_tp"] and count["fp"] <= gate["max_fp"]


def fit(stem: Path, receipt: Path) -> dict:
    weights = {d: stem.with_name(f"{stem.name}-{d}.pt") for d in ("entry", "exit")}
    meta_path = stem.with_suffix(".json")
    if (FUTURE_SOURCE.exists() or any(p.exists() for p in (*weights.values(),
                                                          meta_path, receipt))):
        raise FileExistsError("independent source must stay closed; candidate is immutable")
    future_raw = FUTURE_PLAN.read_bytes()
    future = json.loads(future_raw)
    if (future.get("kind") != "independent_geometry_occlusion_physical_plan_v1"
        or len(future.get("cases", [])) != 6
        or future.get("total_physical_crossings") != 15
        or future.get("predeclared_gate") != {"min_tp": 14, "max_fp": 0}
        or future.get("model_or_decoder_selection_allowed") is not False
        or future.get("thresholds") != {"entry": .95, "exit": .95}
        or future.get("refractory_ms") != 400.):
        raise ValueError("precommitted unseen 15-event physical gate is required")
    old, geometry, edge, sources = load_consumed()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior, prior_meta = frozen.load_new_models(
        RECEIPTS / "geometry-adaptive-successor-plan-20261110.json", device)
    training = [
        (scene, previous.selected_window_indices(scene, entire=False)) for scene in old
    ]
    training += [
        (scene, previous.selected_window_indices(scene, entire=True))
        for scene in geometry for _ in range(GEOMETRY_REPEAT)
    ]
    training += [
        (scene, previous.selected_window_indices(scene, entire=True))
        for scene in edge for _ in range(EDGE_REPEAT)
    ]
    # Keep the source-bound causal windows on host RAM; materialize one GPU
    # batch at a time to avoid occupying the device with a 3 GB tape.
    x = torch.from_numpy(np.concatenate([scene.window[idx] for scene, idx in training]))
    print(f"synthetic training: {len(old)} old, {len(geometry)} existing geometry, "
          f"{len(edge)} camera-left scenes, {len(x)} causal windows", flush=True)
    models = {}
    last_losses = {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        net = fine.FineMotionNet().to(device)
        net.load_state_dict(prior[direction].state_dict())
        y = torch.from_numpy(np.concatenate([
            (scene.targets if direction == "entry"
             else exit_head.exit_targets(scene.times, scene.truth))[idx]
            for scene, idx in training
        ]))
        positives = float(y.sum().item())
        if not 0 < positives < len(y):
            raise ValueError("source labels have no positive or negative causal windows")
        weight = min(8., max(1., (len(y)-positives)/positives))
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(weight, device=device))
        optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            net.train()
            order = torch.randperm(len(x))
            for indices in order.split(BATCH):
                xb, yb = x[indices].to(device), y[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
            if (epoch + 1) % 5 == 0:
                print(f"{direction} epoch {epoch+1}/{EPOCHS} last-loss={loss.item():.5f}",
                      flush=True)
        net.eval()
        models[direction] = net
        last_losses[direction] = round(float(loss.item()), 6)
    scores = {name: previous.count_events(rows, models, device)
              for name, rows in (("old", old), ("geometry", geometry),
                                 ("camera_edge", edge))}
    previous_scores = {
        name: previous.count_events(rows, prior, device)
        for name, rows in (("old", old), ("geometry", geometry),
                           ("camera_edge", edge))
    }
    passed = all(passing(scores[k], gate) for k, gate in DEVELOPMENT_GATE.items())
    print(f"development: new={scores} prior={previous_scores}; pass={passed}", flush=True)
    for direction, path in weights.items():
        torch.save({k: v.detach().cpu() for k, v in models[direction].state_dict().items()},
                   path)
    metadata = dict(
        kind="frozen_synthetic_camera_edge_flow_heads_v1",
        fit_code_sha256=motion_tape.digest(Path(__file__)),
        future_plan_sha256=sha256(future_raw).hexdigest(),
        source_plan_sha256=motion_tape.digest(TRAIN_PLAN),
        previous_weights_sha256s=prior_meta["candidate_model_sha256s"],
        new_weights_sha256s={d: motion_tape.digest(path) for d, path in weights.items()},
        thresholds={"entry": .95, "exit": .95}, refractory_ms=400.,
        seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH,
        geometry_repeat=GEOMETRY_REPEAT, camera_edge_repeat=EDGE_REPEAT,
        training_truths={"old": 118, "geometry": 20, "camera_edge": 10},
        causal_windows=int(len(x)), source_tapes=sources,
        development_gate=DEVELOPMENT_GATE,
        old_model_credit=previous_scores, candidate_credit=scores,
        last_losses=last_losses, development_passed=passed,
        future_source_opened=False, real_training_examples=0,
        production_action="none_keep_P065")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True)+"\n",
                         encoding="utf-8", newline="\n")
    result = dict(metadata, kind="consumed_camera_edge_synthetic_development_v1",
                  metadata_sha256=motion_tape.digest(meta_path),
                  independent_future_gate_eligible=passed,
                  real_precision_recall_claim_allowed=False)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n",
                       encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-stem", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    report = fit(args.model_stem, args.receipt)
    print("development gate passed:", report["development_passed"])
