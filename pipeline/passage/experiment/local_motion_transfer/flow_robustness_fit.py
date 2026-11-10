"""Probe whether camera-motion augmentation reduces physical-scene overfit.

Use the existing frozen two-head 12x16 flow architecture with a limited,
predeclared fine-tuning budget. Train on old consumed scenes and six of the
newly varied physical families; reserve two other *training-designated*
families for loss-based checkpoint selection. The four previously consumed
development families are read only AFTER both weights are frozen. No real
pixels, event scores, or independent source inform augmentation selection.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, edge_camera_gate, exit_head,
    fine_motion_head as fine, geometry_adaptive_fit as geometry,
    motion_tape, viewpoint_diversity_sources as source,
)


ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
SEED = 20261255
EPOCHS = 16
PATIENCE = 4
MIN_EPOCHS = 4
BATCH = 48
LR = .0002
MAX_SHIFT_X = 2
MAX_SHIFT_Y = 1
MOTION_MULTIPLIER_LOG_RANGE = .4
GAUSSIAN_FEATURE_NOISE = .015
GEOMETRY_REPEAT = 2
EDGE_REPEAT = 2
NEW_REPEAT = 3
NEW_INNER_FAMILIES = frozenset({
    "viewpoint-diversity-2026125013", "viewpoint-diversity-2026125015",
})
DEVELOPMENT_GATE = {"min_tp": 8, "max_fp": 0}
PRESERVATION_GATE = {"min_tp": 112, "max_fp": 1}


def augment(x: torch.Tensor) -> torch.Tensor:
    """Shift each camera independently, retain signs and event time order.

    This operates on the log1p nonnegative flow channels, never on actor IDs.
    No horizontal reflection or camera-role swapping is permitted because
    either can change a physical entry into an apparent exit.
    """
    if x.ndim != 5 or x.shape[1:] != (12, 32, 12, 16):
        raise ValueError("expected two 6-channel causal 12x16 flow streams")
    batch = x.shape[0]
    channels = x.reshape(batch * 2, 6, 32, 12, 16)
    planar = channels.reshape(batch * 2, 6 * 32, 12, 16)
    dx = torch.randint(-MAX_SHIFT_X, MAX_SHIFT_X + 1,
                       (batch * 2,), device=x.device)
    dy = torch.randint(-MAX_SHIFT_Y, MAX_SHIFT_Y + 1,
                       (batch * 2,), device=x.device)
    y, z = torch.meshgrid(
        torch.linspace(-1., 1., 12, device=x.device),
        torch.linspace(-1., 1., 16, device=x.device), indexing="ij")
    grid = torch.stack((z, y), dim=-1).expand(batch * 2, -1, -1, -1).clone()
    grid[..., 0] -= dx[:, None, None] * 2 / 15
    grid[..., 1] -= dy[:, None, None] * 2 / 11
    shifted = F.grid_sample(planar, grid, mode="nearest",
                            padding_mode="zeros", align_corners=True)
    per_camera_scale = torch.exp(torch.empty(
        batch * 2, 1, 1, 1, device=x.device).uniform_(
        -MOTION_MULTIPLIER_LOG_RANGE, MOTION_MULTIPLIER_LOG_RANGE))
    shifted = shifted * per_camera_scale
    if GAUSSIAN_FEATURE_NOISE:
        shifted = shifted + GAUSSIAN_FEATURE_NOISE * torch.randn_like(shifted)
    return shifted.clamp_min(0).reshape(batch, 12, 32, 12, 16)


def source_split():
    selected = json.loads(source.PLAN.read_bytes())
    bound = json.loads(source.SOURCE.read_bytes())
    if (bound.get("source_render_plan_sha256") != motion_tape.digest(source.PLAN)
        or selected.get("required_development_gate") != DEVELOPMENT_GATE
        or selected.get("original_preservation_gate") != PRESERVATION_GATE):
        raise ValueError("physical truth plan or gate changed")
    train = fine.read_fine_scenes(
        source.SOURCE, OUTPUT / "viewpoint-diversity-8x8-train-v1",
        OUTPUT / "viewpoint-diversity-12x16-train-v1")
    if (len(train) != 16 or sum(len(s.truth) for s in train) != 20
        or len({s.family for s in train}) != 8):
        raise ValueError("unexpected physical source train composition")
    inner = [s for s in train if s.family in NEW_INNER_FAMILIES]
    fit = [s for s in train if s.family not in NEW_INNER_FAMILIES]
    if (len(inner), len(fit),
        sum(len(s.truth) for s in inner)) != (4, 12, 5):
        raise ValueError("expected two complete inner validation families")
    return fit, inner


def sample_refs(training: list[tuple]) -> np.ndarray:
    chunks = []
    for idx, (scene, indices, repeat) in enumerate(training):
        if repeat < 1 or not len(indices):
            raise ValueError("empty physical training stream")
        refs = np.column_stack((np.full(len(indices), idx, np.int32),
                                np.asarray(indices, np.int32)))
        chunks.append(np.tile(refs, (repeat, 1)))
    return np.concatenate(chunks)


def direction_labels(scenes, direction):
    return [s.targets if direction == "entry"
            else exit_head.exit_targets(s.times, s.truth) for s in scenes]


def inner_loss(net, inner, direction, criterion, device):
    net.eval()
    losses = []
    with torch.inference_mode():
        for scene in inner:
            truth = direction_labels([scene], direction)[0]
            predictions = []
            for section in torch.from_numpy(scene.window).split(64):
                predictions.append(net(section.to(device)).cpu())
            scores = torch.cat(predictions)
            losses.append(float(criterion(scores.to(device),
                                         torch.from_numpy(truth).to(device))))
    return float(np.mean(losses))


def run(result_path: Path, weights_stem: Path):
    weights = {d: weights_stem.with_name(f"{weights_stem.name}-{d}.pt")
               for d in ("entry", "exit")}
    if result_path.exists() or any(p.exists() for p in weights.values()):
        raise FileExistsError("do not overwrite robustness experiment")
    old, shifted, edge, dependencies = edge_camera_fit.load_consumed()
    new_fit, inner = source_split()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predecessor, meta, _ = edge_camera_gate._frozen_candidate(
        edge_camera_fit.FUTURE_PLAN, device)
    training = [(s, geometry.selected_window_indices(s, entire=False), 1)
                for s in old]
    for scenes, repeat in ((shifted, GEOMETRY_REPEAT),
                           (edge, EDGE_REPEAT), (new_fit, NEW_REPEAT)):
        training.extend((s, geometry.selected_window_indices(s, entire=True),
                         repeat) for s in scenes)
    refs = sample_refs(training)
    print("Training", len(refs), "sampled causal windows on",
          len(new_fit) // 2, "new physical families; selecting checkpoints on",
          len(inner) // 2, "different preselected families", flush=True)
    models, histories = {}, {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        model = fine.FineMotionNet().to(device)
        model.load_state_dict(predecessor[direction].state_dict())
        labels = direction_labels([s for s, _, _ in training], direction)
        pos = float(sum(labels[int(i)][int(j)] for i, j in refs))
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            min(8., max(1., (len(refs)-pos) / pos)), device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                      weight_decay=.002)
        best, best_state, best_epoch, patience = float("inf"), None, None, 0
        history = []
        for epoch in range(EPOCHS):
            model.train()
            for batch in torch.randperm(len(refs)).split(BATCH):
                selected = refs[batch.numpy()]
                x = torch.from_numpy(np.stack([
                    training[int(i)][0].window[int(t)] for i, t in selected
                ])).to(device)
                y = torch.tensor([labels[int(i)][int(t)] for i, t in selected],
                                 device=device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(augment(x)), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            score = inner_loss(model, inner, direction, criterion, device)
            history.append(round(score, 6))
            if score < best - 0.0001:
                best = score
                best_epoch = epoch + 1
                best_state = deepcopy({k: v.detach().cpu()
                                       for k, v in model.state_dict().items()})
                patience = 0
            else:
                patience += 1
            print(direction, "epoch", epoch + 1, "inner-loss",
                  round(score, 5), "best", best_epoch, flush=True)
            if epoch + 1 >= MIN_EPOCHS and patience >= PATIENCE:
                break
        if best_state is None:
            raise ValueError("no checkpoint selected on inner source")
        model.load_state_dict(best_state)
        models[direction] = model.eval()
        histories[direction] = dict(best_epoch=best_epoch,
                                    observed_epochs=len(history),
                                    losses=history)
    # Both weight choices are final before reading the four externally
    # reserved physical development families or model event scores.
    for d, path in weights.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in
                    models[d].state_dict().items()}, path)
    dev = fine.read_fine_scenes(
        source.SOURCE, OUTPUT / "viewpoint-diversity-8x8-holdout-v1",
        OUTPUT / "viewpoint-diversity-12x16-holdout-v1")
    if len(dev) != 8 or sum(len(s.truth) for s in dev) != 10:
        raise ValueError("sealed outer physical development incomplete")
    candidate = dict(original=geometry.count_events(old, models, device),
                     inner=geometry.count_events(inner, models, device),
                     development=geometry.count_events(dev, models, device))
    baseline = dict(original=geometry.count_events(old, predecessor, device),
                    inner=geometry.count_events(inner, predecessor, device),
                    development=geometry.count_events(dev, predecessor, device))
    passed = (candidate["original"]["tp"] >= PRESERVATION_GATE["min_tp"]
              and candidate["original"]["fp"] <= PRESERVATION_GATE["max_fp"]
              and candidate["development"]["tp"] >= DEVELOPMENT_GATE["min_tp"]
              and candidate["development"]["fp"] <= DEVELOPMENT_GATE["max_fp"])
    result = dict(
        kind="synthetic_flow_augmentation_early_stop_development_v1",
        code_sha256=motion_tape.digest(Path(__file__)),
        frozen_plan_sha256=motion_tape.digest(source.PLAN),
        source_sha256=motion_tape.digest(source.SOURCE),
        dependencies=dependencies,
        pretrained_sha256s=meta["new_weights_sha256s"],
        selected_weight_sha256s={d: motion_tape.digest(p)
                                 for d, p in weights.items()},
        training_families=sorted({s.family for s in new_fit}),
        inner_selection_families=sorted(NEW_INNER_FAMILIES),
        outer_development_families=sorted({s.family for s in dev}),
        training_windows=len(refs),
        epochs_budget=EPOCHS, early_stop_patience=PATIENCE,
        batch=BATCH, lr=LR, seed=SEED,
        augmentation=dict(horizontal_shift_cells=MAX_SHIFT_X,
                          vertical_shift_cells=MAX_SHIFT_Y,
                          camera_log_magnitude_range=MOTION_MULTIPLIER_LOG_RANGE,
                          feature_gaussian_noise=GAUSSIAN_FEATURE_NOISE),
        histories=histories, baseline=baseline, challenger=candidate,
        development_gate=DEVELOPMENT_GATE, preservation_gate=PRESERVATION_GATE,
        development_passed=passed,
        stage="consumed_synthetic_complete_family_development_only",
        real_training_or_identity_matching=False,
        new_independent_source_evaluated=False,
        production_action="none_keep_P065",
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n",
                           encoding="utf-8", newline="\n")
    print("robustness result", candidate, "predecessor", baseline,
          "passed", passed, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--model-stem", required=True, type=Path)
    args = parser.parse_args()
    run(args.result, args.model_stem)
