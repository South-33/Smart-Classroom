"""Single anonymous two-way event-density model for close physical crossings.

Replace the two binary event heads with one shared compact motion encoder and
two narrow, time-localized physical-transfer targets. Repeated actors and
opposite directions remain separate source-clock events; no person ID enters
the model. Train and select only on already consumed synthetic RGB tapes.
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
    motion_tape, temporal_net, two_way_crowd_fit,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
CACHE = ROOT / "pipeline/passage/experiment/local_motion_transfer/output"
CONSUMED = (
    ("local-motion-two-way-source-freeze-20261110.json", "two-way-motion-v1",
     "68ca84f79ab58812ffbc2d96a1c78e8325f8455ad8bac3a8eabc34c0dc9fea6f"),
    ("local-motion-two-way-successor-source-freeze-20261110.json",
     "two-way-successor-motion-v1",
     "9c4fd63e14cce60ccc6303f136333965b8307c3a25a8fee22d1890fcea899c40"),
)
DIRECTIONS = ("entry", "exit")
SIGMA_MS = 105.0
MIN_ACTIVE_FRAMES = 2
MIN_QUIET_FRAMES = 2
REFRACTORY_MS = 300.0
THRESHOLDS = (0.25, 0.35, 0.45, 0.60, 0.75, 0.85)
CROWD_REPEAT = 3
EPOCHS = 85
SEED = 20261110


def density_targets(times: np.ndarray, truth: list[dict]) -> np.ndarray:
    """Two independent narrow peaks; never merge multiple physical truths."""
    values = np.zeros((len(times), len(DIRECTIONS)), dtype=np.float32)
    for event in truth:
        k = DIRECTIONS.index(event["direction"])
        dt = (times - float(event["timestamp_ms"])) / SIGMA_MS
        np.maximum(values[:, k], np.exp(-0.5 * dt * dt), out=values[:, k])
    return values


def new_model() -> temporal_net.CausalMotionNet:
    """Share the existing 3D motion encoder; two logits cost one final layer."""
    model = temporal_net.CausalMotionNet()
    model.classifier[-1] = nn.Linear(32, len(DIRECTIONS))
    return model


def emit_density(times: np.ndarray, scores: np.ndarray,
                 threshold: float, *, fps: float) -> list[dict]:
    """Causal separate-pulse settlement with short, explicit refractory time.

    Events settle after two quiet score ticks, with the model's existing fixed
    16-source-tick decision delay. A continuous high episode yields one event,
    not a count proportional to its duration. A later distinct pulse can count
    another same-direction person after 300 ms, instead of the old 1400 ms.
    """
    if scores.shape != (len(times), 2) or fps < 10:
        raise ValueError("expected two directional source-clock score streams")
    events = []
    for direction_index, direction in enumerate(DIRECTIONS):
        active = quiet = 0
        last_active = None
        last_emitted = float("-inf")
        for tick, score in zip(times, scores[:, direction_index], strict=True):
            if score >= threshold:
                active += 1
                quiet = 0
                last_active = float(tick)
            elif active:
                quiet += 1
                if quiet < MIN_QUIET_FRAMES:
                    continue
                if (active >= MIN_ACTIVE_FRAMES and
                    last_active - last_emitted > REFRACTORY_MS):
                    events.append(dict(direction=direction,
                                       timestamp_ms=round(last_active, 6),
                                       emitted_ms=round(float(tick) +
                                           temporal_net.DECISION_DELAY_FRAMES * 1000 / fps, 6)))
                    last_emitted = last_active
                active = quiet = 0
                last_active = None
    return sorted(events, key=lambda row: (row["timestamp_ms"], row["direction"]))


def load_consumed(source_name: str, tape_name: str,
                  source_hash: str) -> list[temporal_net.Scene]:
    """Reject changed source, incomplete controls or mismatched cached pixels."""
    source_file = RECEIPTS / source_name
    source_bytes = source_file.read_bytes()
    if sha256(source_bytes).hexdigest() != source_hash:
        raise AssertionError("consumed crowd source changed")
    source = json.loads(source_bytes)
    cache = CACHE / tape_name
    tape = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if (tape.get("source_sha256") != source_hash or
        tape.get("feature_code_sha256") != motion_tape.digest(Path(motion_tape.__file__))):
        raise ValueError("consumed motion fields not bound to sealed RGB")
    groups = {g["name"]: g for g in source["groups"]}
    expected = {(name, arm) for name in groups for arm in ("positive", "control")}
    observed = set()
    scenes = []
    for record in tape["records"]:
        key = record["family"], record["arm"]
        if key not in expected or key in observed:
            raise ValueError("incomplete or duplicated consumed physical source")
        observed.add(key)
        physical = groups[key[0]]["arms"][key[1]]
        path = cache / record["file"]
        if (motion_tape.digest(path) != record["sha256"] or
            record["rgb_sha256"] != physical["frames_sha256"]):
            raise AssertionError("consumed motion fields changed")
        with np.load(path, allow_pickle=False) as archive:
            flow = archive["flow"]
        if len(flow) != physical["source_frames"]:
            raise AssertionError("consumed source frames changed")
        truth = physical["truth_events"]
        windows, times, targets = temporal_net.make_windows(flow, physical["fps"], truth)
        scenes.append(temporal_net.Scene(key[0], key[1], source_hash, "consumed",
                                         physical["fps"], truth, windows, times, targets))
    if observed != expected:
        raise ValueError("missing a paired physical consumed source")
    return scenes


def predict(model: temporal_net.CausalMotionNet, scene: temporal_net.Scene,
            device: torch.device) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        x = torch.from_numpy(scene.window).to(device)
        return np.concatenate([
            torch.sigmoid(model(batch)).cpu().numpy()
            for batch in x.split(64)
        ])


def evaluate(scored: list[tuple[temporal_net.Scene, np.ndarray]],
             threshold: float) -> dict:
    counts = dict(tp=0, fp=0, fn=0)
    rows = []
    for scene, scores in scored:
        events = emit_density(scene.times, scores, threshold, fps=scene.fps)
        credit = credit_events(events, scene.truth)
        for metric in counts:
            counts[metric] += credit[metric]
        rows.append(dict(family=scene.family, arm=scene.arm,
                         events=events, credit=credit))
    return dict(counts=counts, rows=rows)


def fit(reserved_plan: Path, model_path: Path, receipt_path: Path) -> dict:
    if any(path.exists() for path in (model_path, model_path.with_suffix(".json"), receipt_path)):
        raise FileExistsError("count-stream model and scores are immutable")
    frozen_bytes = reserved_plan.read_bytes()
    future = json.loads(frozen_bytes)
    if (future.get("kind") != "independent_two_way_physical_source_plan_v1" or
        len(future["cases"]) != 10 or
        future.get("training_or_threshold_selection_allowed") is not False or
        future.get("predeclared_synthetic_gate") != dict(min_tp=25, max_fp=0)):
        raise ValueError("count-stream reserved gate differs from precommitted selection")
    old = temporal_net.load_scenes([
        (two_way_crowd_fit.RECEIPTS / source, two_way_crowd_fit.CACHE / tape)
        for source, tape in two_way_crowd_fit.OLD_TAPES
    ])
    if len(old) != 64:
        raise ValueError("single-person preservation scenes incomplete")
    crowds = [load_consumed(*row) for row in CONSUMED]
    if [len(items) for items in crowds] != [16, 12]:
        raise ValueError("both previously consumed four-person families required")
    unique = old + [s for subset in crowds for s in subset]
    train_scenes = old + [s for subset in crowds for s in subset] * CROWD_REPEAT
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.concatenate([s.window for s in train_scenes])).to(device)
    y = torch.from_numpy(np.concatenate([
        density_targets(s.times, s.truth) for s in train_scenes
    ])).to(device)
    if (y.sum(dim=0) <= 0).any():
        raise ValueError("both physical directions must have positive training truth")
    weights = torch.clamp((len(y) - y.sum(dim=0)) / y.sum(dim=0), min=1., max=8.)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights)
    model = new_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=temporal_net.LEARNING_RATE,
                                  weight_decay=.001)
    print(f"fitting shared two-direction density on {len(unique)} unique consumed scenes "+
          f"({len(train_scenes)} weighted scene instances)", flush=True)
    for epoch in range(EPOCHS):
        model.train()
        permutation = torch.randperm(len(x), device=device)
        for batch in permutation.split(temporal_net.BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        if (epoch+1) % 20 == 0 or epoch+1 == EPOCHS:
            print(f"epoch {epoch+1}/{EPOCHS} loss {loss.item():.4f}", flush=True)
    scored = [(scene, predict(model, scene, device)) for scene in unique]
    selection = []
    for threshold in THRESHOLDS:
        evaluated = evaluate(scored, threshold)
        old_counts = evaluate(scored[:len(old)], threshold)["counts"]
        crowd_counts = evaluate(scored[len(old):], threshold)["counts"]
        selection.append(dict(threshold=threshold, counts=evaluated["counts"],
                              old=old_counts, crowd=crowd_counts))
        print(f"development {threshold:.2f}: crowd {crowd_counts}, old {old_counts}", flush=True)
    eligible = [row for row in selection if row["counts"]["fp"] == 0]
    # If no candidate is safe even on consumed controls, do not open the holdout.
    chosen = max(eligible, key=lambda row: (
        row["crowd"]["tp"], row["old"]["tp"], row["threshold"]
    )) if eligible else None
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()},
               model_path)
    artifact = dict(kind="frozen_joint_two_way_density_head_v1",
                    model_sha256=motion_tape.digest(model_path),
                    model_code_sha256=motion_tape.digest(Path(__file__)),
                    encoder_code_sha256=motion_tape.digest(Path(temporal_net.__file__)),
                    frozen_reserved_plan_sha256=sha256(frozen_bytes).hexdigest(),
                    consumed_source_sha256s=[row[2] for row in CONSUMED],
                    consumed_old_tape_manifest_sha256s=[
                        motion_tape.digest(two_way_crowd_fit.CACHE / t / "manifest.json")
                        for _, t in two_way_crowd_fit.OLD_TAPES
                    ],
                    peak_target_sigma_ms=SIGMA_MS, refractory_ms=REFRACTORY_MS,
                    training_scenes=len(train_scenes), training_unique_scenes=len(unique),
                    selected_threshold=chosen["threshold"] if chosen else None,
                    development_passed=bool(chosen and chosen["crowd"]["tp"] >= 34
                                            and chosen["old"]["fp"] == 0),
                    threshold_selection="zero false events on all consumed sources, then most crowded physical TP, then old TP, then higher threshold",
                    reserved_holdout_opened=False,
                    production_action="none_keep_P065")
    model_path.with_suffix(".json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    receipt = dict(kind="joint_two_way_density_consumed_development_v1",
                   model_sha256=artifact["model_sha256"],
                   reserved_plan_sha256=artifact["frozen_reserved_plan_sha256"],
                   truth_source="consumed_synthetic_only",
                   thresholds=selection, selected=chosen,
                   development_passed=artifact["development_passed"],
                   production_action="none_keep_P065")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved-plan", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--development", required=True, type=Path)
    args = parser.parse_args()
    result = fit(args.reserved_plan, args.model, args.development)
    print(json.dumps({key: value for key, value in result.items()
                      if key != "thresholds"}, sort_keys=True))


if __name__ == "__main__":
    main()
