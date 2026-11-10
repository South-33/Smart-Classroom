"""Synthetic-only environment-invariance development trial.

Fine-tune the original spatial RGB-flow model on already-consumed physical
worlds, with both original and procedural background appearances. All
validation physical families are excluded from the optimizer and from the
initial model's training. Frozen synthetic actor masks are used only to make
the alternate RGB source, never as network input or an identity cue.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, exit_head, fine_motion_gate, fine_motion_head as fine,
    geometry_adaptive_fit as geometry_fit, motion_tape,
    visual_domain_probe as appearance,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
SEED = 20261156
EPOCHS = 32
LR = 0.0003
BATCH = 48
VAL_GATE = {"min_tp": 5, "max_fp": 0}
ORIGINAL_GATE = {"min_tp": 112, "max_fp": 1}


def source_arms() -> dict[tuple[str, str], dict]:
    sources = {}
    for name in (
        "geometry-occlusion-independent-source-20261110.json",
        "geometry-adaptive-successor-source-20261110.json",
        "camera-edge-training-source-20261110.json",
    ):
        path = RECEIPTS / name
        source = json.loads(path.read_bytes())
        if source.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
            raise ValueError("invalid consumed synthetic source")
        for group in source["groups"]:
            for arm in ("positive", "control"):
                key = (group["name"], arm)
                if key in sources:
                    raise ValueError("duplicated physical source arm")
                sources[key] = group["arms"][arm]
    return sources


def augmented_scene(scene: fine.FineScene, source: dict):
    altered, mask_hash = appearance.perturbed_flow(source)
    windows, times, targets = fine.make_fine_windows(altered, scene.fps, scene.truth)
    if not np.array_equal(times, scene.times):
        raise ValueError("background appearance changed the source clock")
    return replace(scene, window=windows, targets=targets), dict(
        family=scene.family, arm=scene.arm,
        source_rgb_sha256=source["frames_sha256"],
        rendered_visible_mask_sha256=mask_hash,
        derived_flow_sha256=hashlib.sha256(altered.tobytes()).hexdigest(),
    )


def split_development(old: list, geometry: list, edge: list):
    # The initial fine-spatial-v1 checkpoint used ONLY the 124 old scenes.
    # These three later families were held out from this trial's optimizer,
    # even though an earlier camera-edge diagnostic has already consumed them.
    changed = [*geometry, *edge]
    grouped = {}
    for scene in changed:
        grouped.setdefault(scene.family, []).append(scene)
    if (len(old) != 124 or len(grouped) != 12
        or any(len(group) != 2 or {s.arm for s in group} !=
               {"positive", "control"} for group in grouped.values())):
        raise ValueError("expected complete synthetic pairs")
    train = [scene for family, group in grouped.items()
             if family not in appearance.SELECTED for scene in group]
    validation = [scene for family, group in grouped.items()
                  if family in appearance.SELECTED for scene in group]
    if (len(train), len(validation)) != (18, 6):
        raise ValueError("invalid family-disjoint development partition")
    return train, validation


def passed(credit: dict, gate: dict) -> bool:
    return credit["tp"] >= gate["min_tp"] and credit["fp"] <= gate["max_fp"]


def fit(model_stem: Path, result_path: Path) -> dict:
    targets = [model_stem.with_name(f"{model_stem.name}-{d}.pt")
               for d in ("entry", "exit")]
    if result_path.exists() or any(path.exists() for path in targets):
        raise FileExistsError("cannot overwrite a completed development trial")
    old, geometry, edge, dependencies = edge_camera_fit.load_consumed()
    train, validation = split_development(old, geometry, edge)
    bindings = source_arms()
    records = []
    augmented_train = []
    augmented_val = []
    for scene in [*train, *validation]:
        composed, provenance = augmented_scene(
            scene, bindings[scene.family, scene.arm])
        records.append(provenance)
        if scene.family in appearance.SELECTED:
            augmented_val.append(composed)
        else:
            augmented_train.append(composed)
        print("prepared procedural", scene.family, scene.arm, flush=True)

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    initial = fine_motion_gate._load_frozen(
        fine.MODEL_DIR / "fine-spatial-v1",
        RECEIPTS / "spatial-resolution-independent-plan-20261110.json",
        device)
    # The exact same physical truth is deliberately presented through two
    # background appearances; no synthetic mask or actor ID enters x.
    training = [(s, geometry_fit.selected_window_indices(s, entire=False))
                for s in old]
    training += [(s, geometry_fit.selected_window_indices(s, entire=True))
                 for s in [*train, *augmented_train]]
    x = torch.from_numpy(np.concatenate([s.window[idx] for s, idx in training]))
    print("synthetic training windows", len(x),
          "train families", len(train) // 2,
          "validation families", len(validation) // 2, flush=True)
    fitted = {}
    losses = {}
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        net = fine.FineMotionNet().to(device)
        net.load_state_dict(initial[direction]["model"].state_dict())
        y = torch.from_numpy(np.concatenate([
            (scene.targets if direction == "entry"
             else exit_head.exit_targets(scene.times, scene.truth))[indices]
            for scene, indices in training
        ]))
        positives = float(y.sum().item())
        if not 0 < positives < len(y):
            raise ValueError("no positive or negative synthetic event labels")
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            min(8., max(1., (len(y) - positives) / positives)), device=device))
        optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            net.train()
            for indices in torch.randperm(len(x)).split(BATCH):
                bx, by = x[indices].to(device), y[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(net(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
            if (epoch + 1) % 8 == 0:
                print(direction, "epoch", epoch + 1,
                      "last_loss", round(float(loss.item()), 6), flush=True)
        fitted[direction] = net.eval()
        losses[direction] = round(float(loss.item()), 6)
    old_credit = geometry_fit.count_events(old, fitted, device)
    original_credit = geometry_fit.count_events(validation, fitted, device)
    composed_credit = geometry_fit.count_events(augmented_val, fitted, device)
    initial_models = {d: m["model"] for d, m in initial.items()}
    baseline = dict(
        original=geometry_fit.count_events(old, initial_models, device),
        validation_original=geometry_fit.count_events(validation, initial_models, device),
        validation_procedural=geometry_fit.count_events(augmented_val, initial_models, device))
    results = dict(original=old_credit, validation_original=original_credit,
                   validation_procedural=composed_credit)
    gate_passed = (passed(old_credit, ORIGINAL_GATE)
                   and passed(original_credit, VAL_GATE)
                   and passed(composed_credit, VAL_GATE))
    for direction, path in zip(("entry", "exit"), targets):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in
                    fitted[direction].state_dict().items()}, path)
    report = dict(
        kind="consumed_synthetic_procedural_background_training_v1",
        source_code_sha256=motion_tape.digest(Path(__file__)),
        compositor_code_sha256=motion_tape.digest(Path(appearance.__file__)),
        synthetic_source_provenance=dependencies,
        input_model_weights={d: initial[d]["model_sha256"] for d in initial},
        output_model_weights={d: motion_tape.digest(path)
                              for d, path in zip(("entry", "exit"), targets)},
        train_families=sorted({s.family for s in train}),
        validation_families=sorted({s.family for s in validation}),
        augmented_rgb_sources=records,
        seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH,
        windows=int(len(x)), last_losses=losses,
        controls=baseline, candidate=results,
        original_gate=ORIGINAL_GATE, validation_gate=VAL_GATE,
        development_passed=gate_passed,
        evaluation_stage="consumed_family_disjoint_synthetic_development",
        independent_evidence=False,
        real_school_accuracy_claim_allowed=False,
        production_action="none_keep_P065")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print("synthetic development", results, "control", baseline,
          "gate", gate_passed, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-stem", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    fit(args.model_stem, args.result)
