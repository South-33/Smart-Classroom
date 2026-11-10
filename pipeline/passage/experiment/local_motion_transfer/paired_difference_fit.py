"""Probe counterfactual paired supervision on consumed synthetic camera views.

Positive and control clips share the same camera clock, background and most
actors, but differ in the physical route of one or two actors. The additional
loss asks the *camera-local* head for the change in event probability implied
by that physical difference; it does not see actor IDs or cross-camera tracks.

Validation families are left out of every gradient step, including fine-tuning.
This is a synthetic development test, never an independent or real-world gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, fine_motion_gate, fine_motion_head as fine,
    geometry_adaptive_fit as previous, motion_tape,
)


ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
VALIDATION_FAMILIES = frozenset({
    "geometry-occlusion-2026118107",
    "geometry-occlusion-2026118307",
    "edge-camera-2026119107",
})
SEED = 20261203
EPOCHS = 24
LR = .00035
BATCH = 48
PAIR_REPEAT = 3
PAIR_LOSS_SCALE = 1.5
PRESERVATION_GATE = {"min_tp": 112, "max_fp": 1}
UNSEEN_FAMILY_GATE = {"min_tp": 5, "max_fp": 0}


def split_pairs(changed: list[fine.FineScene]):
    grouped: dict[str, dict[str, fine.FineScene]] = {}
    for scene in changed:
        arms = grouped.setdefault(scene.family, {})
        if scene.arm in arms or scene.arm not in ("positive", "control"):
            raise ValueError("duplicated or missing paired arm")
        arms[scene.arm] = scene
    if len(grouped) != 12 or any(set(arms) != {"positive", "control"}
                                 for arms in grouped.values()):
        raise ValueError("expected twelve complete consumed physical pairs")
    train = [arms for family, arms in grouped.items()
             if family not in VALIDATION_FAMILIES]
    validation = [scene for family, arms in grouped.items()
                  if family in VALIDATION_FAMILIES for scene in arms.values()]
    if len(train) != 9 or len(validation) != 6:
        raise ValueError("family-disjoint synthetic development split changed")
    for arms in train:
        pos, control = arms["positive"], arms["control"]
        if not np.array_equal(pos.times, control.times):
            raise ValueError("paired arms must use the same camera clock")
    return train, validation


def contrastive_difference_loss(
    positive: torch.Tensor, control: torch.Tensor,
    positive_truth: torch.Tensor, control_truth: torch.Tensor,
) -> torch.Tensor:
    """Match the change in probability, including equality for shared actors."""
    desired = positive_truth - control_truth
    observed = torch.sigmoid(positive) - torch.sigmoid(control)
    return ((observed - desired).square() * (1 + 5 * desired.abs())).mean()


def labels(scene: fine.FineScene, direction: str, radius_ms: float = 200.) -> np.ndarray:
    if not 0 < radius_ms <= 200.:
        raise ValueError("target radius must be positive and at most 200 ms")
    return np.asarray([
        any(event["direction"] == direction
            and abs(float(event["timestamp_ms"]) - tick) <= radius_ms
            for event in scene.truth)
        for tick in scene.times
    ], dtype=np.float32)


def safe_negative_mask(scene: fine.FineScene, direction: str) -> np.ndarray:
    """Exclude ambiguity near physical events when mining hard negatives."""
    return np.asarray([
        not any(event["direction"] == direction
            and abs(float(event["timestamp_ms"]) - tick) <= 300.
            for event in scene.truth)
        for tick in scene.times
    ], dtype=bool)


def passed(credit: dict, gate: dict) -> bool:
    return credit["tp"] >= gate["min_tp"] and credit["fp"] <= gate["max_fp"]


def fit(report_path: Path, model_stem: Path, *, radius_ms: float = 200.,
        hard_negative_weight: float = 0.) -> dict:
    if not 0 < radius_ms <= 200. or not 0. <= hard_negative_weight <= 1.:
        raise ValueError("unsupported target width or negative mining weight")
    if report_path.exists() or any(path.exists() for path in (
        model_stem.with_name(f"{model_stem.name}-{d}.pt")
        for d in ("entry", "exit")
    )):
        raise FileExistsError("do not overwrite the pairwise development trial")
    old, geometry, edge, dependencies = edge_camera_fit.load_consumed()
    paired, validation = split_pairs([*geometry, *edge])
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = fine_motion_gate._load_frozen(
        fine.MODEL_DIR / "fine-spatial-v1",
        fine.RECEIPTS / "spatial-resolution-independent-plan-20261110.json",
        device,
    )
    training = [(s, previous.selected_window_indices(s, entire=False))
                for s in old]
    for arms in paired:
        for scene in arms.values():
            training.extend([(scene, previous.selected_window_indices(scene, entire=True))]
                            * PAIR_REPEAT)
    x = torch.from_numpy(np.concatenate([scene.window[idx]
                                         for scene, idx in training]))
    print("training", len(old), "original scenes and", len(paired),
          "paired physical families; family-disjoint validation", len(validation),
          "scenes; windows", len(x), flush=True)
    fitted = {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + (direction == "exit"))
        net = fine.FineMotionNet().to(device)
        net.load_state_dict(base[direction]["model"].state_dict())
        y = torch.from_numpy(np.concatenate([labels(scene, direction, radius_ms)[idx]
                                             for scene, idx in training]))
        positives = float(y.sum())
        if not 0 < positives < len(y):
            raise ValueError("missing physical positive or negative windows")
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            min(8., max(1., (len(y) - positives) / positives)), device=device))
        optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            net.train()
            for indices in torch.randperm(len(x)).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(net(x[indices].to(device)), y[indices].to(device))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
            # Every pair stays aligned at the original camera clock. Penalize
            # spurious changes at the common first event as well as missing
            # differences where only the positive arm physically crosses.
            for arms in paired:
                pos, ctrl = arms["positive"], arms["control"]
                target_pos = torch.from_numpy(labels(pos, direction, radius_ms))
                target_ctrl = torch.from_numpy(labels(ctrl, direction, radius_ms))
                negatives_pos = torch.from_numpy(safe_negative_mask(pos, direction))
                negatives_ctrl = torch.from_numpy(safe_negative_mask(ctrl, direction))
                for indices in torch.randperm(len(pos.window)).split(BATCH):
                    inputs = torch.from_numpy(np.concatenate([
                        pos.window[indices], ctrl.window[indices]], axis=0)).to(device)
                    a, b = net(inputs).chunk(2)
                    ya, yb = target_pos[indices].to(device), target_ctrl[indices].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = (criterion(a, ya) + criterion(b, yb)) / 2
                    loss = loss + PAIR_LOSS_SCALE * contrastive_difference_loss(a, b, ya, yb)
                    if hard_negative_weight:
                        # A few high-valued false pulses in complete controls
                        # can survive BCE dominated by easy zero windows.
                        # Penalize the worst non-event logits, never pixels
                        # or predictions from validation families.
                        negative = torch.cat([
                            a[negatives_pos[indices].to(device)],
                            b[negatives_ctrl[indices].to(device)],
                        ])
                        if len(negative):
                            worst = negative.topk(min(4, len(negative))).values
                            loss = loss + hard_negative_weight * F.softplus(worst).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.)
                    optimizer.step()
            if (epoch + 1) % 6 == 0:
                print(direction, "epoch", epoch + 1, "/", EPOCHS,
                      "last-loss", round(float(loss.detach()), 5), flush=True)
        fitted[direction] = net.eval()
    base_models = {d: b["model"] for d, b in base.items()}
    old_credit = previous.count_events(old, fitted, device)
    held_credit = previous.count_events(validation, fitted, device)
    base_old = previous.count_events(old, base_models, device)
    base_held = previous.count_events(validation, base_models, device)
    development_passed = (passed(old_credit, PRESERVATION_GATE)
                          and passed(held_credit, UNSEEN_FAMILY_GATE))
    model_paths = {d: model_stem.with_name(f"{model_stem.name}-{d}.pt")
                   for d in fitted}
    for direction, path in model_paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in fitted[direction].state_dict().items()}, path)
    receipt = dict(
        kind="paired_difference_synthetic_development_v1",
        evaluation_stage="consumed_family_disjoint_synthetic_development",
        independent_evaluation=False,
        code_sha256=motion_tape.digest(Path(__file__)),
        input_sources=dependencies,
        original_pretrained_weights={d: base[d]["model_sha256"] for d in base},
        trained_weights={d: motion_tape.digest(path) for d, path in model_paths.items()},
        seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH,
        target_radius_ms=radius_ms, hard_negative_weight=hard_negative_weight,
        train_families=sorted(arms["positive"].family for arms in paired),
        validation_families=sorted(VALIDATION_FAMILIES),
        training_windows=len(x), training_truths=sum(len(s.truth) for s in old)
        + sum(len(s.truth) for arms in paired for s in arms.values()),
        validation_truths=sum(len(s.truth) for s in validation),
        previous_model=dict(original=base_old, validation=base_held),
        paired_model=dict(original=old_credit, validation=held_credit),
        development_gates=dict(original=PRESERVATION_GATE, validation=UNSEEN_FAMILY_GATE),
        development_passed=development_passed,
        real_accuracy_claim_allowed=False,
        production_action="none_keep_P065",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8", newline="\n")
    print("consumed family-disjoint synthetic development", receipt["paired_model"],
          "previous", receipt["previous_model"], "passed", development_passed,
          flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--model-stem", required=True, type=Path)
    parser.add_argument("--radius-ms", type=float, default=200.)
    parser.add_argument("--hard-negative-weight", type=float, default=0.)
    args = parser.parse_args()
    fit(args.result, args.model_stem, radius_ms=args.radius_ms,
        hard_negative_weight=args.hard_negative_weight)


if __name__ == "__main__":
    main()
