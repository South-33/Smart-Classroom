"""Train a synthetic camera-view invariant successor without changing inference.

All physical truths and RGB used here were consumed in earlier experiments.
Horizontal image reflection swaps the signed horizontal flow channels; small
zero-filled translations alter frame placement, not crossing time or direction.
The separately precommitted future physical source is never loaded.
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
    exit_head, fine_motion_head, geometry_adaptive_fit as previous_fit,
    geometry_adaptive_gate as previous_gate, motion_tape,
)

ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
SEED = 20261191
EPOCHS = 30
LR = .00025
BATCH = 48
REPEAT_PER_GEOMETRY_SCENE = 3
THRESHOLDS = {"entry": .95, "exit": .95}


def _shift_no_wrap(camera: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Change framing of the whole observation clock; never wrap actor pixels."""
    if abs(dx) > 1 or abs(dy) > 1:
        raise ValueError("only slight synthetic frame translations are supported")
    result = torch.roll(camera, shifts=(dy, dx), dims=(-2, -1))
    if dx > 0:
        result[..., :dx] = 0
    elif dx < 0:
        result[..., dx:] = 0
    if dy > 0:
        result[..., :dy, :] = 0
    elif dy < 0:
        result[..., dy:, :] = 0
    return result


def transform_camera_flow(camera: torch.Tensor, *, flip: bool,
                          dx: int, dy: int) -> torch.Tensor:
    """Physically consistent image-left-right reflection of log1p signed flow.

    Channel convention: right, left, down, up, magnitude, moving fraction.
    Only the first two signed channels swap when the image is mirrored.
    """
    if camera.ndim != 5 or camera.shape[1] != 6 or camera.shape[-2:] != (12, 16):
        raise ValueError("expected N x 6 x clock x 12 x 16 camera flow windows")
    if flip:
        camera = camera.flip(-1)[:, [1, 0, 2, 3, 4, 5]]
    else:
        camera = camera.clone()
    return _shift_no_wrap(camera, dx, dy)


def augment_flow(batch: torch.Tensor) -> torch.Tensor:
    """Per-camera stochastic view transforms, invariant over each time window."""
    if batch.ndim != 5 or batch.shape[1:] != (12, 32, 12, 16):
        raise ValueError("expected 12-channel causal paired-camera flow windows")
    output = batch.clone()
    for camera in (0, 1):
        start = 6 * camera
        flip = bool(torch.rand(()) < .5)
        dx = int(torch.randint(-1, 2, (1,)).item())
        dy = int(torch.randint(-1, 2, (1,)).item())
        output[:, start:start+6] = transform_camera_flow(
            batch[:, start:start+6], flip=flip, dx=dx, dy=dy)
    return output


def get_training():
    old, first, sources = previous_fit.load_scenes()
    second_source = RECEIPTS / "geometry-adaptive-successor-source-20261110.json"
    second = fine_motion_head.read_fine_scenes(
        second_source, CACHE / "geometry-adaptive-successor-8x8-v1",
        CACHE / "geometry-adaptive-successor-12x16-v1")
    previous_decision = json.loads(
        (RECEIPTS / "geometry-adaptive-successor-independent-decision-20261110.json")
        .read_text(encoding="utf-8"))
    if (previous_decision.get("decision") !=
            "failed_precommitted_event_gate_retain_as_research_only"
        or previous_decision["source_sha256"] != motion_tape.digest(second_source)
        or len(old) != 124 or len(first) != 8 or len(second) != 8
        or sum(len(s.truth) for s in old) != 118
        or sum(len(s.truth) for s in [*first, *second]) != 20):
        raise ValueError("geometry and original training inputs must all be consumed")
    sources.append(dict(source=second_source.name,
                        source_sha256=motion_tape.digest(second_source),
                        spatial_manifest_sha256=motion_tape.digest(
                            CACHE / "geometry-adaptive-successor-12x16-v1/manifest.json")))
    return old, [*first, *second], sources


def fit(future_plan: Path, stem: Path, receipt: Path) -> dict:
    output_weights = {d: stem.with_name(f"{stem.name}-{d}.pt")
                      for d in ("entry", "exit")}
    metadata_path = stem.with_suffix(".json")
    if any(path.exists() for path in (*output_weights.values(), metadata_path, receipt)):
        raise FileExistsError("cannot overwrite fitted experiment or source record")
    future_bytes = future_plan.read_bytes()
    future = json.loads(future_bytes)
    older = json.loads((RECEIPTS / "geometry-occlusion-independent-plan-20261110.json")
                       .read_text(encoding="utf-8"))
    newer = json.loads((RECEIPTS / "geometry-adaptive-successor-plan-20261110.json")
                       .read_text(encoding="utf-8"))
    if (future.get("kind") != "independent_geometry_occlusion_physical_plan_v1"
        or future.get("model_or_decoder_selection_allowed") is not False
        or future.get("total_physical_crossings") != 15
        or future.get("predeclared_gate") != {"min_tp": 14, "max_fp": 0}
        or future.get("thresholds") != THRESHOLDS
        or future.get("refractory_ms") != 400.
        or len(future.get("cases", [])) != 6
        or {c["seed"] for c in future["cases"]} &
           {c["seed"] for c in [*older["cases"], *newer["cases"]]}):
        raise ValueError("six unseen, source-blind physical families must be frozen")
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old, geometry, sources = get_training()
    baseline, baseline_meta = previous_gate.load_new_models(
        RECEIPTS / "geometry-adaptive-successor-plan-20261110.json", device)
    training = []
    for scene in old:
        training.append((scene, previous_fit.selected_window_indices(scene, entire=False)))
    for scene in geometry:
        indices = previous_fit.selected_window_indices(scene, entire=True)
        training.extend([(scene, indices)] * REPEAT_PER_GEOMETRY_SCENE)
    x = torch.from_numpy(np.concatenate([
        s.window[idx] for s, idx in training])).to(device)
    models = {}
    losses = {}
    print(f"source-bound consumed windows={len(x)}, old-scenes={len(old)}, "
          f"geometry-scenes={len(geometry)}, gpu={device}", flush=True)
    for direction in ("entry", "exit"):
        torch.manual_seed(SEED + int(direction == "exit"))
        model = fine_motion_head.FineMotionNet().to(device)
        model.load_state_dict(baseline[direction].state_dict())
        y = torch.from_numpy(np.concatenate([
            (s.targets if direction == "entry" else
             exit_head.exit_targets(s.times, s.truth))[idx]
            for s, idx in training])).to(device)
        positives = float(y.sum())
        if not 0 < positives < len(y):
            raise ValueError("no positive or negative physical training windows")
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(min(8., max(1., (len(y)-positives)/positives)),
                                    device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                      weight_decay=.001)
        for epoch in range(EPOCHS):
            model.train()
            shuffled = torch.randperm(len(x), device=device)
            for idx in shuffled.split(BATCH):
                augmented = augment_flow(x[idx])
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(augmented), y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            if (epoch+1) % 5 == 0 or epoch+1 == EPOCHS:
                print(f"{direction} epoch {epoch+1}/{EPOCHS} "
                      f"last-loss={loss.item():.4f}", flush=True)
        models[direction] = model.eval()
        losses[direction] = round(float(loss.item()), 6)
    old_credit = previous_fit.count_events(old, models, device)
    geometry_credit = previous_fit.count_events(geometry, models, device)
    previous_old = previous_fit.count_events(old, baseline, device)
    previous_geometry = previous_fit.count_events(geometry, baseline, device)
    passed = (old_credit["tp"] >= 112 and old_credit["fp"] <= 1
              and geometry_credit["tp"] >= 19 and geometry_credit["fp"] <= 1)
    print(f"old {old_credit} / before {previous_old}; "
          f"geometry {geometry_credit} / before {previous_geometry}; "
          f"development_passed={passed}", flush=True)
    for direction, path in output_weights.items():
        torch.save({name: value.detach().cpu()
                    for name, value in models[direction].state_dict().items()}, path)
    metadata = dict(kind="frozen_synthetic_geometry_invariant_flow_heads_v1",
                    fit_code_sha256=motion_tape.digest(Path(__file__)),
                    future_plan_sha256=sha256(future_bytes).hexdigest(),
                    predecessor_metadata_sha256=motion_tape.digest(
                        Path(previous_fit.__file__).parent / "geometry-adaptive-v1.json"),
                    predecessor_weight_sha256s=baseline_meta["candidate_model_sha256s"],
                    model_sha256s={d: motion_tape.digest(p) for d, p in output_weights.items()},
                    thresholds=THRESHOLDS, refractory_ms=400.,
                    training_scenes=len(old)+len(geometry),
                    training_truths=118+20, selected_windows=len(x),
                    epochs=EPOCHS, lr=LR, batch=BATCH,
                    seed=SEED, repeated_geometry=REPEAT_PER_GEOMETRY_SCENE,
                    augmentations="per-camera signed-flow-consistent horizontal image reflection and 1-cell zero-padded x/y shifts on the causal clock",
                    source_tapes=sources,
                    old_previous_credit=previous_old, old_new_credit=old_credit,
                    geometry_previous_credit=previous_geometry,
                    geometry_new_credit=geometry_credit,
                    losses=losses, development_passed=passed,
                    independent_source_opened=False,
                    production_action="none_keep_P065")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True)+"\n",
                             encoding="utf-8", newline="\n")
    report = dict(metadata, kind="consumed_synthetic_geometry_invariance_development_v1",
                  metadata_sha256=motion_tape.digest(metadata_path),
                  independently_testable=passed,
                  real_accuracy_claim_allowed=False)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n",
                       encoding="utf-8", newline="\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--future-plan", required=True, type=Path)
    parser.add_argument("--model-stem", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    print(f"development result: {fit(args.future_plan, args.model_stem, args.receipt)['development_passed']}")


if __name__ == "__main__":
    main()
