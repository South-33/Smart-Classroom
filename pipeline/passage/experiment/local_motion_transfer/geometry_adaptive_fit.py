"""Synthetic-only geometry adaptation of the frozen 12x16 flow model.

Old source worlds protect event preservation while newly consumed shifted-view
worlds provide camera/foreground variation. The separately frozen future
physical plan must be committed before fitting and never enters this process.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    exit_head, fine_motion_gate, fine_motion_head, fine_settlement,
    motion_tape,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
MODEL_DIR = Path(fine_motion_head.__file__).parent
SEED = 20261188
EPOCHS = 30
LR = .0004
BATCH = 48
NEW_REPEAT = 6


def load_scenes():
    old = []
    sources = []
    for source, name in fine_motion_head.CONSUMED:
        coarse = CACHE / name
        fine = (CACHE / "quiet-burst-spatial-12x16-v2"
                if name == "quiet-burst-heldout-v1" else CACHE / f"fine-{name}")
        old.extend(fine_motion_head.read_fine_scenes(RECEIPTS / source, coarse, fine))
        sources.append(dict(source=source,
                            source_sha256=motion_tape.digest(RECEIPTS / source),
                            spatial_manifest_sha256=motion_tape.digest(fine / "manifest.json")))
    new_source = RECEIPTS / "geometry-occlusion-independent-source-20261110.json"
    new = fine_motion_head.read_fine_scenes(
        new_source, CACHE / "geometry-occlusion-8x8-v1",
        CACHE / "geometry-occlusion-12x16-v1")
    if len(old) != 124 or len(new) != 8 or (
        sum(len(s.truth) for s in old) != 118
        or sum(len(s.truth) for s in new) != 10
    ):
        raise ValueError("expected complete consumed 118+10 synthetic crossing truths")
    sources.append(dict(source=new_source.name,
                        source_sha256=motion_tape.digest(new_source),
                        spatial_manifest_sha256=motion_tape.digest(
                            CACHE / "geometry-occlusion-12x16-v1/manifest.json")))
    return old, new, sources


def selected_window_indices(scene, *, entire: bool) -> np.ndarray:
    if entire:
        return np.arange(len(scene.times))
    # Keep all near-transfer clock windows and a deterministic sample of
    # background/non-crossing states. Exclude no control scene outright.
    evenly = np.linspace(0, len(scene.times)-1, num=24, dtype=np.int64)
    related = np.asarray([
        i for i, t in enumerate(scene.times)
        if any(abs(float(e["timestamp_ms"]) - t) <= 650. for e in scene.truth)
    ], dtype=np.int64)
    return np.unique(np.concatenate([evenly, related]))


def count_events(scenes, models, device):
    counts = dict(tp=0, fp=0, fn=0)
    for scene in scenes:
        scores = {direction: fine_motion_head.predict(model, scene, device)
                  for direction, model in models.items()}
        events = fine_settlement.settle_both(
            scene.times, scores["entry"], scores["exit"], scene.fps,
            entry_threshold=.95, exit_threshold=.95)
        credit = credit_events(events, scene.truth)
        for metric in counts:
            counts[metric] += credit[metric]
    return counts


def fit(future_plan: Path, stem: Path, receipt: Path):
    outputs = {
        d: stem.with_name(f"{stem.name}-{d}.pt") for d in ("entry", "exit")
    }
    meta_path = stem.with_suffix(".json")
    if any(p.exists() for p in (*outputs.values(), meta_path, receipt)):
        raise FileExistsError("geometry successor freeze must never be overwritten")
    future_raw = future_plan.read_bytes()
    future = json.loads(future_raw)
    original = json.loads(
        (RECEIPTS / "geometry-occlusion-independent-plan-20261110.json")
        .read_text(encoding="utf-8"))
    if (future.get("kind") != "independent_geometry_occlusion_physical_plan_v1"
        or future.get("predeclared_gate") != dict(min_tp=8, max_fp=0)
        or future.get("model_or_decoder_selection_allowed") is not False
        or future.get("thresholds") != dict(entry=.95, exit=.95)
        or future.get("refractory_ms") != 400.
        or len(future.get("cases", [])) != 4
        or {c["seed"] for c in future["cases"]}
            & {c["seed"] for c in original["cases"]}):
        raise ValueError("separate unopened geometry gate must be frozen before fit")
    old, changed, sources = load_scenes()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = fine_motion_gate._load_frozen(
        MODEL_DIR / "fine-spatial-v1",
        RECEIPTS / "spatial-resolution-independent-plan-20261110.json",
        device)
    all_training = []
    for scene in old:
        all_training.append((scene, selected_window_indices(scene, entire=False)))
    for scene in changed:
        idx = selected_window_indices(scene, entire=True)
        all_training.extend([(scene, idx)] * NEW_REPEAT)
    x = torch.from_numpy(np.concatenate([
        scene.window[idx] for scene, idx in all_training
    ])).to(device)
    models = {}
    epoch_end_losses = {}
    print(f"training {len(old)} old and {len(changed)} shifted-view consumed scenes, "
          f"{len(x)} selected causal windows, gpu={device}", flush=True)
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        net = fine_motion_head.FineMotionNet().to(device)
        net.load_state_dict(frozen[direction]["model"].state_dict())
        y = torch.from_numpy(np.concatenate([
            (scene.targets if direction == "entry"
             else exit_head.exit_targets(scene.times, scene.truth))[idx]
            for scene, idx in all_training
        ])).to(device)
        positives = float(y.sum().item())
        if not 0 < positives < len(y):
            raise AssertionError("both positive and negative physical windows needed")
        weight = min(8., max(1., (len(y)-positives)/positives))
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(weight, device=device))
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=LR, weight_decay=.001)
        for epoch in range(EPOCHS):
            net.train()
            shuffle = torch.randperm(len(x), device=device)
            for batch in shuffle.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(net(x[batch]), y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
            if (epoch+1) % 5 == 0 or epoch+1 == EPOCHS:
                print(f"{direction} epoch {epoch+1}/{EPOCHS}, "
                      f"last-loss={loss.item():.4f}", flush=True)
        epoch_end_losses[direction] = round(float(loss.item()), 5)
        models[direction] = net.eval()
    old_credit = count_events(old, models, device)
    changed_credit = count_events(changed, models, device)
    baseline_old = count_events(old, {d: m["model"] for d, m in frozen.items()}, device)
    baseline_changed = count_events(changed, {d: m["model"] for d, m in frozen.items()}, device)
    passed = (changed_credit["tp"] >= 8 and changed_credit["fp"] <= 1
              and old_credit["tp"] >= 108 and old_credit["fp"] <= 2)
    print(f"consumed development result old={old_credit} "
          f"new-shift={changed_credit} passed={passed}", flush=True)
    # The weights are saved regardless of outcome, but only a passing
    # development result authorizes opening the separately frozen future RGB.
    for d, path in outputs.items():
        torch.save({k: v.detach().cpu() for k, v in models[d].state_dict().items()},
                   path)
    metadata = dict(kind="frozen_synthetic_geometry_adaptive_flow_heads_v1",
                    fit_code_sha256=motion_tape.digest(Path(__file__)),
                    future_plan_sha256=sha256(future_raw).hexdigest(),
                    original_model_sha256s={d: m["model_sha256"] for d, m in frozen.items()},
                    candidate_model_sha256s={d: motion_tape.digest(path) for d, path in outputs.items()},
                    selected_thresholds={"entry": .95, "exit": .95},
                    refractory_ms=400., epochs=EPOCHS, lr=LR, seed=SEED,
                    batch=BATCH, shifted_view_repeat=NEW_REPEAT,
                    selected_windows=int(len(x)), source_tapes=sources,
                    consumed_old_truths=118, consumed_shifted_truths=10,
                    original_old_credit=baseline_old,
                    original_shifted_credit=baseline_changed,
                    new_old_credit=old_credit, new_shifted_credit=changed_credit,
                    last_losses=epoch_end_losses,
                    development_passed=passed, future_source_opened=False,
                    production_action="none_keep_P065")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, sort_keys=True, indent=2)+"\n",
                         encoding="utf-8", newline="\n")
    report = dict(metadata, kind="consumed_geometry_adaptive_synthetic_development_v1",
                  metadata_sha256=motion_tape.digest(meta_path),
                  independent_future_gate_eligible=passed,
                  real_school_accuracy_claim_allowed=False)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n",
                       encoding="utf-8", newline="\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--future-plan", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = fit(args.future_plan, args.model_stem, args.receipt)
    print("development passed:", result["development_passed"])


if __name__ == "__main__":
    main()
