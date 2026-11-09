"""Frozen-P065 event-level entry-head learning: preserve true pulses, remove false.

Only the two existing entry readout rows can change. Synthetic truth supplies
offline event labels, not runtime identity or output routing. P065 settlement,
decoder, camera observations, temporal encoder, and exit expert stay intact.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math

import torch
from torch.nn import functional as F

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import TEACHER
from pipeline.passage.experiment.orphan_negative_relearn.paired_train import (
    NEGATIVE_SPEC, POSITIVE_SPEC, OUT, SOURCE_FPS,
)
from pipeline.passage.experiment.orphan_negative_relearn.run import score_events
from pipeline.passage.scene_crossing import (
    DECISION_DELAY_MS, EVENT_LANES, SceneCrossingSettlement,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, _calibration_frames, _events_for_logits, build_examples,
)
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth


TRAIN_SEED, DEV_SEED = 2026111161, 2026111162
DEVICE = torch.device("cuda")


class _PeakCaptureSettlement(SceneCrossingSettlement):
    """Keep the actual decoder evidence beside an otherwise unchanged event."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.peak_by_event_id = {}

    def _emit_decoded(self, *, lane_index, decoded, emitted_at_ms,
                      event_timestamp_ms=None, support_pair=None):
        key = (f"{self.run_id}:joint-scene:{EVENT_LANES[lane_index]}:"
               f"{self._event_count}:0")
        super()._emit_decoded(
            lane_index=lane_index, decoded=decoded,
            emitted_at_ms=emitted_at_ms,
            event_timestamp_ms=event_timestamp_ms, support_pair=support_pair,
        )
        self.peak_by_event_id[key] = (lane_index, decoded)


def _settled_with_exact_peaks(world, logits, *, thresholds, prominence):
    settlement = _PeakCaptureSettlement(
        run_id=world.world_id, thresholds=thresholds,
        peak_prominence=prominence,
    )
    frames = _calibration_frames(world)
    probabilities = logits.sigmoid().tolist()
    for index, (frame, scores) in enumerate(zip(frames, probabilities, strict=True)):
        if world.endpoint_edges:
            settlement._record_support_endpoint_lifecycle(world.endpoint_edges[index])
        settlement.settle_frame(frame, scores)
    if frames:
        settlement.flush(frames[-1].timestamp_ms + settlement.settle_ms)
    events = tuple(settled_events_from_snapshot(
        {"events": list(settlement._events)}, stream_id=world.world_id,
    ))
    return events, settlement.peak_by_event_id


def make_worlds(seed: int, *, smoke: bool, workers: int):
    training = seed == TRAIN_SEED
    return build_examples(
        split=f"event-margin-{'smoke' if smoke else 'full'}-{seed}",
        seed=seed, scale=.0002 if smoke else (.002 if training else .001),
        multi_crossing=4 if smoke else (24 if training else 16),
        continuous_stream=4 if smoke else (24 if training else 16),
        local_multiplicity=4 if smoke else (24 if training else 16),
        handoff_robustness=0,
        dense_crowd=4 if smoke else (48 if training else 32),
        family_specs=load_family_specs([NEGATIVE_SPEC, POSITIVE_SPEC]),
        family_count=6 if smoke else (80 if training else 48),
        dataset_workers=workers, source_fps_values=SOURCE_FPS,
    )


@torch.inference_mode()
def teacher_event_features(teacher, worlds, *, thresholds, prominence):
    """Materialize only frozen readout inputs at P065-settled event peaks."""
    teacher.eval()
    features, hidden_features, base, lanes, labels, families = [], [], [], [], [], []
    seen = Counter()
    for world in worlds:
        people = world.people.unsqueeze(0).to(DEVICE)
        masks = world.people_mask.unsqueeze(0).to(DEVICE)
        if teacher.entry_excludes_retired_tracklets:
            masks = masks & (people[..., 68] != -2.0)
        metadata = world.camera_meta.unsqueeze(0).to(DEVICE)
        hidden = teacher._forward_hidden(people, masks, metadata)
        entry_readout = teacher.head[:2](hidden)[0]
        model_logits = teacher(
            people, world.people_mask.unsqueeze(0).to(DEVICE), metadata,
        )[0].cpu()
        events, peak_by_id = _settled_with_exact_peaks(
            world, model_logits, thresholds=thresholds, prominence=prominence,
        )
        if not seen["settlement_parity_checked"]:
            reference_events = _events_for_logits(
                world, model_logits, thresholds=thresholds,
                peak_prominence=prominence,
            )
            if events != reference_events:
                raise AssertionError("Peak capture changed installed settlement events")
            seen["settlement_parity_checked"] += 1
        matches, _, _ = _match_events_to_truth(
            events, world.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        truth_events = {index for index, _ in matches}
        timestamps = world.timestamps_ms.numpy()
        for event_index, event in enumerate(events):
            if event.direction != "entry" or not event.evidence_timestamps_ms:
                continue
            if len(event.evidence_ids) != 1 or event.evidence_ids[0] not in peak_by_id:
                raise AssertionError("Missing exact decoded P065 peak for a settled entry")
            lane, decoded = peak_by_id[event.evidence_ids[0]]
            # The decoder backdates physical evidence by 700 ms, but the
            # settlement can also replace the event time with a support edge.
            # Only the captured decoded peak identifies the actual score frame.
            peak_time = float(decoded.evidence_timestamp_ms) + DECISION_DELAY_MS
            sample_index = int(abs(timestamps - peak_time).argmin())
            if abs(float(timestamps[sample_index]) - peak_time) > 50.01:
                raise AssertionError("Decoded P065 score peak lies outside the model grid")
            captured_logit = teacher.head[2](entry_readout[sample_index])[lane]
            actual_logit = model_logits[sample_index, 0, lane]
            if not torch.allclose(captured_logit, actual_logit.to(DEVICE), atol=2e-5):
                raise AssertionError("Frozen readout disagrees with causal P065 logits")
            if float(actual_logit.sigmoid()) + 1e-5 < thresholds[lane][0]:
                raise AssertionError("Settled P065 entry peak score is below its decoder threshold")
            if abs(float(actual_logit.sigmoid()) - decoded.confidence) > 2e-5:
                raise AssertionError("Captured P065 peak does not match decoder confidence")
            features.append(entry_readout[sample_index].cpu())
            hidden_features.append(hidden[0, sample_index].cpu())
            base.append(float(actual_logit))
            lanes.append(lane)
            labels.append(int(event_index in truth_events))
            families.append(world.family)
            seen["entry_true" if event_index in truth_events else "entry_false"] += 1
            if world.family == "reconstruction:persistent-outside-inside-emergence":
                seen["negative_family_false"] += 1
    if not features:
        raise RuntimeError("No P065 event features found; cannot train event objective")
    data = {
        "features": torch.stack(features).to(DEVICE),
        "hidden": torch.stack(hidden_features).to(DEVICE),
        "base_logits": torch.tensor(base, device=DEVICE),
        "lanes": torch.tensor(lanes, dtype=torch.long, device=DEVICE),
        "truth": torch.tensor(labels, dtype=torch.bool, device=DEVICE),
        "family": families,
    }
    return data, dict(seen)


def margin_loss(delta_logits, base_logits, lanes, truth, thresholds, *, weight):
    """Penalize only event-specific changes, with a hard true-pulse floor."""
    changed = base_logits + delta_logits.gather(1, lanes[:, None]).squeeze(1)
    thresholds_logits = torch.tensor(
        [math.log(thresholds[lane][0] / (1 - thresholds[lane][0])) for lane in range(2)],
        device=changed.device,
    )
    matched = F.relu(base_logits[truth] + .15 - changed[truth]).square().mean() if truth.any() else changed.sum() * 0
    denied = F.relu(changed[~truth] - thresholds_logits[lanes[~truth]] + .15).square().mean() if (~truth).any() else changed.sum() * 0
    return weight * matched + denied, {"true_pulse_penalty": float(matched.detach()),
                                      "false_pulse_penalty": float(denied.detach())}


def hard_safe(baseline, candidate, *, lost):
    """A precision gain cannot trade away any already-correct crossing."""
    return (
        lost == 0
        and candidate["total"]["tp"] >= baseline["total"]["tp"]
        and candidate["broad"]["fp"] <= baseline["broad"]["fp"]
        and candidate["negative"]["fp"] <= baseline["negative"]["fp"] - 2
        and candidate["total"]["fp"] <= baseline["total"]["fp"] - 4
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.epochs < 1 or args.workers < 1:
        parser.error("Use laptop CUDA and positive workers and epochs")
    out = OUT / ("event-margin-smoke.json" if args.smoke else "event-margin-full.json")
    candidate_path = OUT / ("event-margin-smoke.pt" if args.smoke else "event-margin-full.pt")
    if out.exists() or candidate_path.exists():
        parser.error("Refusing to overwrite existing trial selection result")
    teacher, metadata, teacher_sha = load_scene_crossing_checkpoint(TEACHER)
    teacher = teacher.to(DEVICE).eval()
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    train = make_worlds(TRAIN_SEED, smoke=args.smoke, workers=args.workers)
    dev = make_worlds(DEV_SEED, smoke=args.smoke, workers=args.workers)
    with torch.inference_mode():
        dev_teacher_logits = _batched_logits_for_examples(
            teacher, dev, batch_size=24, device=DEVICE,
        )
    baseline, baseline_matches = score_events(
        dev, dev_teacher_logits, thresholds=thresholds, prominence=prominence,
    )
    train_data, train_census = teacher_event_features(
        teacher, train, thresholds=thresholds, prominence=prominence,
    )
    # Inference-mode tensors cannot be saved as inputs for a trainable Linear's
    # backward pass. Clone once into ordinary detached tensors at this boundary.
    for key in ("features", "base_logits", "lanes", "truth"):
        train_data[key] = train_data[key].clone().detach()
    if train_census.get("entry_true", 0) < 10 or train_census.get("negative_family_false", 0) < 2:
        parser.error("P065 event learning mechanism lacks true/negative training coverage")
    if baseline["negative"]["fp"] < 2 or baseline["broad"]["tp"] < 10:
        parser.error("Synthetic dev P065 event safety population is insufficient")
    print(json.dumps({"phase": "preflight", "train_worlds": len(train),
                      "dev_worlds": len(dev), "train_events": train_census,
                      "baseline": baseline}), flush=True)

    torch.manual_seed(2026111164)
    delta = torch.nn.Linear(64, 2).to(DEVICE)
    torch.nn.init.zeros_(delta.weight)
    torch.nn.init.zeros_(delta.bias)
    optimizer = torch.optim.AdamW(delta.parameters(), lr=.005, weight_decay=.02)
    original_weight = teacher.head[2].weight.detach().clone()
    original_bias = teacher.head[2].bias.detach().clone()
    evaluations = []
    selected_delta = None
    selected_epoch = 0
    selected_key = None
    for epoch in range(1, args.epochs + 1):
        delta.train()
        train_delta = delta(train_data["features"])
        loss, parts = margin_loss(
            train_delta, train_data["base_logits"], train_data["lanes"],
            train_data["truth"], thresholds, weight=6.0,
        )
        loss += .002 * (delta.weight.square().mean() + delta.bias.square().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch not in ((1, 3, 6) if args.smoke else (1, 5, 10, 20, 40, 60)):
            continue
        teacher.head[2].weight.data[:2] = original_weight[:2] + delta.weight.detach()
        teacher.head[2].bias.data[:2] = original_bias[:2] + delta.bias.detach()
        with torch.inference_mode():
            logits = _batched_logits_for_examples(
                teacher, dev, batch_size=24, device=DEVICE,
            )
        candidate, candidate_matches = score_events(
            dev, logits, thresholds=thresholds, prominence=prominence,
        )
        lost = sum(len(baseline_matches[key] - candidate_matches[key])
                   for key in baseline_matches)
        eligible = hard_safe(baseline, candidate, lost=lost)
        key = (-candidate["total"]["tp"], candidate["total"]["fp"])
        if eligible and (selected_key is None or key < selected_key):
            selected_delta = (delta.weight.detach().cpu().clone(),
                              delta.bias.detach().cpu().clone())
            selected_key, selected_epoch = key, epoch
        row = {"epoch": epoch, "train_loss": round(float(loss.detach()), 6),
               "train_parts": parts, "metrics": candidate,
               "lost_matched_truths": lost, "eligible": eligible}
        evaluations.append(row)
        print(json.dumps({"phase": "selection", **row}), flush=True)
        teacher.head[2].weight.data[:2] = original_weight[:2]
        teacher.head[2].bias.data[:2] = original_bias[:2]
    if selected_delta is not None:
        teacher.head[2].weight.data[:2] += selected_delta[0].to(DEVICE)
        teacher.head[2].bias.data[:2] += selected_delta[1].to(DEVICE)
        payload = torch.load(TEACHER, map_location="cpu", weights_only=True)
        payload["state_dict"] = {key: value.detach().cpu()
                                 for key, value in teacher.state_dict().items()}
        payload["research_origin"] = {"kind": "synthetic_event_margin_entry_head",
                                      "qualification": "synthetic_dev_only"}
        torch.save(payload, candidate_path)
    result = {
        "kind": "frozen_encoder_entry_event_margin_v4_synthetic_only",
        "teacher_sha256": teacher_sha,
        "negative_spec_sha256": hashlib.sha256(NEGATIVE_SPEC.read_bytes()).hexdigest(),
        "positive_spec_sha256": hashlib.sha256(POSITIVE_SPEC.read_bytes()).hexdigest(),
        "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED,
        "train_worlds": len(train), "dev_worlds": len(dev),
        "train_census": train_census, "baseline": baseline,
        "objective": "event_only_hard_true_pulse_floor_and_false_event_logit_margin",
        "configuration": {"trainable": "entry_last_linear_130_parameters_only",
                          "source_fps": list(SOURCE_FPS), "learning_rate": .005,
                          "weight_true": 6.0, "false_event_margin_logit": .15,
                          "true_floor_logit": .15, "l2": .002, "epochs": args.epochs},
        "evaluations": evaluations,
        "selected_epoch": selected_epoch,
        "decision": ("synthetic_dev_pass_holdout_unopened" if selected_delta is not None
                     else "synthetic_development_safety_rejection"),
        "production_action": "none_P065_retained",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "result", "decision": result["decision"],
                      "selected_epoch": selected_epoch, "path": str(out)}), flush=True)


if __name__ == "__main__":
    main()
