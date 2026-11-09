"""Can existing P065 entry-peak features distinguish true and false crossings?

Diagnostic only. Score supervised probes on already-consumed synthetic folds;
never use their labels at runtime and never promote a probe into a candidate.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import TEACHER
from pipeline.passage.experiment.orphan_negative_relearn.event_margin import (
    DEVICE, DEV_SEED, TRAIN_SEED, make_worlds, teacher_event_features,
)
from pipeline.passage.experiment.orphan_negative_relearn.run import OUT
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint


def auc(scores, labels):
    """Exact pairwise probability with average handling of ties."""
    if scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("AUC expects one score and one label for each event")
    positive = scores[labels]
    negative = scores[~labels]
    if not len(positive) or not len(negative):
        return None
    return float(((positive[:, None] > negative[None, :]).mean()
                  + .5 * (positive[:, None] == negative[None, :]).mean()))


def probe(train, dev, *, input_name, nonlinear):
    torch.manual_seed(2026111169)
    x = train[input_name].clone().detach()
    y = train["truth"].float().clone().detach()
    dim = x.shape[-1]
    model = (nn.Sequential(nn.Linear(dim, 48), nn.GELU(), nn.Linear(48, 1))
             if nonlinear else nn.Linear(dim, 1)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.05)
    weights = torch.where(y > 0, 1.0 / max(1, int(y.sum())),
                          1.0 / max(1, int((1-y).sum())))
    weights = weights * len(y) * .5
    for _ in range(120):
        pred = model(x).flatten()
        loss = (F.binary_cross_entropy_with_logits(pred, y, reduction="none")
                * weights).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        train_score = model(x).sigmoid().flatten().cpu().numpy()
        dev_score = model(dev[input_name]).sigmoid().flatten().cpu().numpy()
    train_truth = y.cpu().numpy().astype(bool)
    truth = dev["truth"].cpu().numpy().astype(bool)
    families = np.array(dev["family"])
    target_negative = families == "reconstruction:persistent-outside-inside-emergence"
    positive_control = families == "reconstruction:persistent-outside-real-entry-control"
    # Pick a high-recall threshold on training only.  Development remains a
    # diagnostic readout, not a selection source for any deployed classifier.
    threshold = float(np.quantile(train_score[train_truth], .05))
    keep = dev_score >= threshold
    preserve_train_all = float(train_score[train_truth].min())
    strict_keep = dev_score >= preserve_train_all
    return {
        "input": input_name,
        "model": "nonlinear_48_hidden" if nonlinear else "linear",
        "train_events": len(train_score),
        "train_auc": auc(train_score, train_truth),
        "dev_auc": auc(dev_score, truth),
        "dev_events": len(dev_score),
        "train_5pct_positive_quantile_threshold": threshold,
        "dev_true_events": int(truth.sum()),
        "dev_true_events_preserved": int((keep & truth).sum()),
        "dev_false_events": int((~truth).sum()),
        "dev_false_events_rejected": int((~keep & ~truth).sum()),
        "target_negative_false_events": int(target_negative.sum()),
        "target_negative_false_rejected": int((~keep & target_negative).sum()),
        "positive_control_true_events": int((positive_control & truth).sum()),
        "positive_control_true_preserved": int((keep & positive_control & truth).sum()),
        "train_all_positive_preservation_threshold": preserve_train_all,
        "dev_at_train_all_positive_preservation": {
            "true_events_preserved": int((strict_keep & truth).sum()),
            "false_events_rejected": int((~strict_keep & ~truth).sum()),
            "target_negative_false_rejected": int((~strict_keep & target_negative).sum()),
            "positive_control_true_preserved": int((strict_keep & positive_control & truth).sum()),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result_path = OUT / "event-information-probe.json"
    if result_path.exists() or not torch.cuda.is_available():
        parser.error("Refuse to overwrite diagnostic; laptop CUDA required")
    model, md, sha = load_scene_crossing_checkpoint(TEACHER)
    model = model.to(DEVICE).eval()
    thresholds = tuple(tuple(float(x) for x in row) for row in md["thresholds"])
    prominence = float(md["architecture"]["peak_prominence"])
    train = make_worlds(TRAIN_SEED, smoke=False, workers=args.workers)
    dev = make_worlds(DEV_SEED, smoke=False, workers=args.workers)
    train_events, train_census = teacher_event_features(
        model, train, thresholds=thresholds, prominence=prominence)
    dev_events, dev_census = teacher_event_features(
        model, dev, thresholds=thresholds, prominence=prominence)
    result = {
        "kind": "consumed_synthetic_frozen_P065_representation_probe",
        "data_origin": "synthetic_only",
        "control_sha256": sha,
        "train_seed": TRAIN_SEED,
        "dev_seed": DEV_SEED,
        "train_census": train_census,
        "dev_census": dev_census,
        "probes": [],
        "decision": "information_diagnostic_only_not_a_candidate",
    }
    for input_name in ("features", "hidden"):
        for nonlinear in (False, True):
            row = probe(train_events, dev_events, input_name=input_name,
                        nonlinear=nonlinear)
            result["probes"].append(row)
            print(json.dumps({"phase": "information_probe", **row}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "result", "output": str(result_path)}), flush=True)


if __name__ == "__main__":
    main()
