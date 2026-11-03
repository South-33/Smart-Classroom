"""Synthetic-only dense short-window exit-count information probe.

This asks whether frozen P065 exit hidden state can represent 0/1/2+ observable
exits in a delayed trailing window. It does not change production, settlement,
thresholds, or reviewed-real evaluation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/window-count-information-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/window-count-information-result-20261104.json"

PROTOCOL = {
    "train_seed": 2026111701,
    "dev_seed": 2026111702,
    "model_seed": 2026111703,
    "train_scale": 0.001,
    "dev_scale": 0.001,
    "train_counts": {
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 64,
        "handoff_robustness": 8,
        "dense_crowd": 48,
        "tangential_edge_transfer": 16,
    },
    "dev_counts": {
        "multi_crossing": 16,
        "continuous_stream": 8,
        "local_multiplicity": 32,
        "handoff_robustness": 4,
        "dense_crowd": 24,
        "tangential_edge_transfer": 12,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "window_ms": 1500.0,
    "decision_lag_ms": 700.0,
    "count_classes": 3,
    "hidden_dim": 32,
    "epochs": 8,
    "batch_size": 4096,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "dataset_workers": 2,
}

ACCEPTANCE = {
    "overall_two_plus_auc_min": 0.90,
    "overall_two_plus_ap_min": 0.80,
    "overall_two_plus_ap_gain_over_p065_overflow_min": 0.05,
    "local_multiplicity_two_plus_ap_min": 0.80,
    "dense_crowd_two_plus_ap_min": 0.70,
    "overall_any_exit_ap_min": 0.90,
    "failure": "Reject the count-output direction before decoder/runtime integration. No rescue tuning on these dev seeds.",
}


class CountHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(live.JOINT_DIM, int(PROTOCOL["hidden_dim"])),
            nn.ReLU(),
            nn.Linear(int(PROTOCOL["hidden_dim"]), int(PROTOCOL["count_classes"])),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


def _canonical_sha(value: Mapping[str, Any]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    return {
        "schema_version": 1,
        "kind": "passage_window_count_information_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_synthetic_data",
        "question": "Can frozen P065 hidden state predict a dense delayed 1.5 s trailing exit count (0/1/2+) strongly enough to justify replacing peak/lane multiplicity with count reconciliation?",
        "distinction": {
            "ordinal_20260929": "Old ordinal supervision predicted same-tick one_or_more/two_or_more, so the second class had only 9 positives in 1312 train worlds. This target persists for a 1.5 s trailing window and is dense for close sequential exits.",
            "set_loss_20260929": "Old set loss kept per-tick reusable heatmap lanes. This probe removes lane assignment from the learning target and asks only for recent event count.",
            "head_retrain_20261103": "Old frozen-backbone head retrain kept the binary heatmap objective and decoder. This probe changes the target to delayed rolling count and is diagnostic-only.",
        },
        "data_policy": {
            "synthetic_only": True,
            "reviewed_real_used": False,
            "rendered_close_pair_used_for_selection": False,
            "no_rescue_tuning_after_failed_dev": True,
        },
        "production_baseline": {
            "path": "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt",
            "sha256": sha256_file(SOURCE),
            "changed": False,
        },
        "target": {
            "direction": "exit only; P065 entry is untouched",
            "observable_truth_only": True,
            "definition": "At model tick t, classify the number of observable physical exits with truth time in (t-700ms-1500ms, t-700ms], clipped to 2+.",
            "reason": "The fixed 700 ms lag preserves the installed decision-delay semantics while the 1.5 s window gives close sequential events dense multiplicity supervision.",
        },
        "model": "Freeze P065 completely. Train only a 96->32->3 MLP over the frozen exit hidden state. No lifecycle, tracker ID, actor ID, Recognition identity or cross-camera identity is an input.",
        "baseline_scores": {
            "two_plus": "P065 exit overflow sigmoid probability",
            "any_exit": "max of P065 exit primary/overflow sigmoid probabilities",
        },
        "protocol": PROTOCOL,
        "acceptance": ACCEPTANCE,
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "owner_sources_sha256": _canonical_sha(owners),
        "if_passes": "Freeze a separate fresh synthetic runtime decoder experiment. Do not use this dev set to tune that decoder and do not replay reviewed real yet.",
    }


def _build(split: str, *, train: bool):
    prefix = "train" if train else "dev"
    counts = PROTOCOL[f"{prefix}_counts"]
    return training.build_examples(
        split=f"window-count-information-{prefix}",
        scale=float(PROTOCOL[f"{prefix}_scale"]),
        seed=int(PROTOCOL[f"{prefix}_seed"]),
        multi_crossing=int(counts["multi_crossing"]),
        continuous_stream=int(counts["continuous_stream"]),
        local_multiplicity=int(counts["local_multiplicity"]),
        handoff_robustness=int(counts["handoff_robustness"]),
        dense_crowd=int(counts["dense_crowd"]),
        tangential_edge_transfer=int(counts["tangential_edge_transfer"]),
        dataset_workers=int(PROTOCOL["dataset_workers"]),
        source_fps_values=tuple(float(v) for v in PROTOCOL["source_fps"]),
    )


def _count_targets(example: training.SceneCrossingExample) -> torch.Tensor:
    exit_times = sorted(
        float(truth.timestamp_ms)
        for truth in example.truth_events
        if truth.direction == "exit" and truth.key in example.observable_event_keys
    )
    window = float(PROTOCOL["window_ms"])
    lag = float(PROTOCOL["decision_lag_ms"])
    values = []
    for timestamp in example.timestamps_ms.tolist():
        end = float(timestamp) - lag
        start = end - window
        count = sum(start < value <= end + 1e-9 for value in exit_times)
        values.append(min(2, count))
    return torch.tensor(values, dtype=torch.long)


@torch.inference_mode()
def _prepare(base: live.SceneCrossingDirectionalModel, examples: Sequence[training.SceneCrossingExample], device: torch.device):
    rows = []
    base = base.to(device).eval()
    for example in examples:
        people = example.people.unsqueeze(0).to(device)
        mask = example.people_mask.unsqueeze(0).to(device)
        meta = example.camera_meta.unsqueeze(0).to(device)
        hidden = base.exit_expert._forward_hidden(people, mask, meta)[0].cpu()
        logits = base.exit_expert(people, mask, meta)[0, :, 1, :].cpu()
        rows.append({
            "world_id": example.world_id,
            "family": example.family,
            "hidden": hidden,
            "targets": _count_targets(example),
            "baseline_any": torch.sigmoid(logits).max(dim=-1).values,
            "baseline_two": torch.sigmoid(logits[..., 1]),
        })
    return rows


def _flatten(rows: Sequence[Mapping[str, Any]], key: str) -> torch.Tensor:
    return torch.cat([row[key] for row in rows], dim=0)


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool()
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = torch.argsort(scores, descending=False, stable=True)
    sorted_scores = scores[order]
    sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    ends = torch.cumsum(counts, dim=0).to(torch.float64)
    starts = ends - counts.to(torch.float64) + 1.0
    average_ranks = (starts + ends) * 0.5
    group_ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positive_counts = torch.zeros(len(counts), dtype=torch.float64)
    positive_counts.scatter_add_(0, group_ids, sorted_labels)
    positive_rank_sum = float((average_ranks * positive_counts).sum())
    return float((positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def _ap(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool()
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_scores = scores[order]
    sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    group_ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positive_counts = torch.zeros(len(counts), dtype=torch.float64)
    positive_counts.scatter_add_(0, group_ids, sorted_labels)
    cumulative_positive = torch.cumsum(positive_counts, dim=0)
    cumulative_total = torch.cumsum(counts, dim=0).to(torch.float64)
    precision = cumulative_positive / cumulative_total
    return float((precision * positive_counts).sum().item() / positives)


def _metrics(rows: Sequence[Mapping[str, Any]], scores_by_row: Sequence[torch.Tensor]) -> dict[str, Any]:
    families = sorted({str(row["family"]) for row in rows})

    def summarize(indices: Sequence[int]) -> dict[str, Any]:
        targets = torch.cat([rows[i]["targets"] for i in indices])
        scores = torch.cat([scores_by_row[i] for i in indices])
        two = targets >= 2
        any_exit = targets >= 1
        return {
            "ticks": int(len(targets)),
            "two_plus_ticks": int(two.sum()),
            "any_exit_ticks": int(any_exit.sum()),
            "two_plus_auc": _auc(scores[:, 2], two),
            "two_plus_ap": _ap(scores[:, 2], two),
            "any_exit_auc": _auc(1.0 - scores[:, 0], any_exit),
            "any_exit_ap": _ap(1.0 - scores[:, 0], any_exit),
        }

    result = {"overall": summarize(list(range(len(rows)))), "by_family": {}}
    for family in families:
        indices = [i for i, row in enumerate(rows) if row["family"] == family]
        result["by_family"][family] = summarize(indices)
    return result


def _baseline_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores = []
    for row in rows:
        targets = row["targets"]
        # Three columns only to reuse the metric function. Column 2 is the
        # installed overflow score; 1-column-0 is the installed any-exit score.
        values = torch.zeros((len(targets), 3), dtype=torch.float32)
        values[:, 0] = 1.0 - row["baseline_any"]
        values[:, 2] = row["baseline_two"]
        scores.append(values)
    return _metrics(rows, scores)


def _accept(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    overall = candidate["overall"]
    local = candidate["by_family"].get("local_multiplicity", {})
    dense = candidate["by_family"].get("dense_crowd", {})
    baseline_ap = baseline["overall"].get("two_plus_ap")
    checks = {
        "overall_two_plus_auc": (overall.get("two_plus_auc") or 0.0) >= ACCEPTANCE["overall_two_plus_auc_min"],
        "overall_two_plus_ap": (overall.get("two_plus_ap") or 0.0) >= ACCEPTANCE["overall_two_plus_ap_min"],
        "overall_two_plus_ap_gain": (
            baseline_ap is not None
            and overall.get("two_plus_ap") is not None
            and overall["two_plus_ap"] - baseline_ap >= ACCEPTANCE["overall_two_plus_ap_gain_over_p065_overflow_min"]
        ),
        "local_multiplicity_two_plus_ap": (local.get("two_plus_ap") or 0.0) >= ACCEPTANCE["local_multiplicity_two_plus_ap_min"],
        "dense_crowd_two_plus_ap": (dense.get("two_plus_ap") or 0.0) >= ACCEPTANCE["dense_crowd_two_plus_ap_min"],
        "overall_any_exit_ap": (overall.get("any_exit_ap") or 0.0) >= ACCEPTANCE["overall_any_exit_ap_min"],
    }
    return {"pass": all(checks.values()), "checks": checks}


def _run() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("protocol", "acceptance", "helper_sha256", "owner_sources", "owner_sources_sha256"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"window-count freeze mismatch: {key}")
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")

    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 directional source required")
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 source changed after freeze")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))

    with exclusive_heavy_job(ROOT, action="window-count-information-probe"):
        train_examples = _build("train", train=True)
        dev_examples = _build("dev", train=False)
        if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
            raise RuntimeError("Passage scored sources changed during dataset build")
        train_rows = _prepare(base, train_examples, device)
        dev_rows = _prepare(base, dev_examples, device)
        train_hidden = _flatten(train_rows, "hidden")
        train_targets = _flatten(train_rows, "targets")
        counts = torch.bincount(train_targets, minlength=int(PROTOCOL["count_classes"])).to(torch.float64)
        if bool((counts == 0).any()):
            raise RuntimeError(f"count target class missing from training data: {counts.tolist()}")
        class_weights = torch.sqrt(counts.sum() / counts)
        class_weights /= class_weights.mean()
        class_weights = class_weights.to(torch.float32)

        head = CountHead().to(device)
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=float(PROTOCOL["learning_rate"]), weight_decay=float(PROTOCOL["weight_decay"])
        )
        generator = torch.Generator().manual_seed(int(PROTOCOL["model_seed"]))
        history = []
        best_loss = float("inf")
        best_epoch = 0
        best_state = deepcopy(head.state_dict())
        dev_hidden = _flatten(dev_rows, "hidden").to(device)
        dev_targets = _flatten(dev_rows, "targets").to(device)

        for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
            head.train()
            order = torch.randperm(len(train_targets), generator=generator)
            total = 0.0
            batches = 0
            for start in range(0, len(order), int(PROTOCOL["batch_size"])):
                index = order[start : start + int(PROTOCOL["batch_size"])]
                hidden = train_hidden[index].to(device)
                target = train_targets[index].to(device)
                loss = F.cross_entropy(head(hidden), target, weight=class_weights.to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
                batches += 1
            head.eval()
            with torch.inference_mode():
                dev_loss = float(F.cross_entropy(head(dev_hidden), dev_targets, weight=class_weights.to(device)))
            row = {"epoch": epoch, "train_loss": total / max(1, batches), "dev_loss": dev_loss}
            history.append(row)
            print(json.dumps({"phase": "window_count_train", **row}), flush=True)
            if dev_loss < best_loss - 1e-12:
                best_loss = dev_loss
                best_epoch = epoch
                best_state = deepcopy({key: value.detach().cpu() for key, value in head.state_dict().items()})

        head.load_state_dict(best_state)
        head.to(device).eval()
        scores = []
        with torch.inference_mode():
            for row in dev_rows:
                scores.append(torch.softmax(head(row["hidden"].to(device)), dim=-1).cpu())
        candidate = _metrics(dev_rows, scores)
        baseline = _baseline_metrics(dev_rows)
        acceptance = _accept(candidate, baseline)

    result = {
        "schema_version": 1,
        "kind": "passage_window_count_information_result",
        "date": "2026-11-04",
        "decision": "eligible_for_fresh_runtime_decoder_experiment" if acceptance["pass"] else "reject_count_output_direction_before_runtime",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_model_sha256": source_sha,
        "thresholds_unchanged": metadata["thresholds"],
        "protocol": PROTOCOL,
        "acceptance": acceptance,
        "train_worlds": len(train_rows),
        "dev_worlds": len(dev_rows),
        "train_target_counts": [int(v) for v in counts.tolist()],
        "class_weights": [float(v) for v in class_weights.tolist()],
        "selected_epoch": best_epoch,
        "selected_dev_loss": best_loss,
        "history": history,
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": "Information/output diagnostic only. No thresholds or decoder are selected here. A pass only authorizes a separately frozen fresh synthetic runtime experiment.",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({
        "decision": result["decision"],
        "selected_epoch": result["selected_epoch"],
        "acceptance": result["acceptance"],
        "baseline_overall": result["baseline_dev"]["overall"],
        "candidate_overall": result["candidate_dev"]["overall"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
