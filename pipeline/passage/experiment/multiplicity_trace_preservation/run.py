"""Fresh synthetic smoke for anonymous camera-local trace preservation.

P065 pools people into camera/set summaries before learned temporal processing.
This experiment keeps the frozen P065 person encoder and anonymous set pool, then
runs each of the existing 2 cameras x 4 anonymous slots through one shared causal
trace stack before adding a zero-initialized residual to the frozen P065 exit
frame vector. The installed exit temporal stack/head and decoder stay frozen.
No numeric tracker ID, actor ID, Recognition identity, persistent identity, or
cross-camera identity is a learned input.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
    print_resource_summary,
    recommended_dataset_workers,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/multiplicity-trace-preservation-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/multiplicity-trace-preservation-smoke-20261104.json"
CHECKPOINT = ROOT / "pipeline/passage/output/tmp/multiplicity-trace-preservation-smoke-20261104.pt"

PROTOCOL = {
    "train_seed": 2026111201,
    "dev_seed": 2026111202,
    "model_seed": 2026111203,
    "train_scale": 0.002,
    "dev_scale": 0.001,
    "train_multi_crossing": 48,
    "dev_multi_crossing": 24,
    "train_continuous_stream": 24,
    "dev_continuous_stream": 16,
    "train_local_multiplicity": 96,
    "dev_local_multiplicity": 48,
    "train_handoff_robustness": 16,
    "dev_handoff_robustness": 8,
    "train_dense_crowd": 64,
    "dev_dense_crowd": 40,
    "train_tangential_edge_transfer": 48,
    "dev_tangential_edge_transfer": 32,
    "source_fps": (15.0, 20.0, 30.0),
    "trace_dilations": (1, 2, 4, 8),
    "epochs": 10,
    "batch_size": 8,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "source_preservation_weight": 1.0,
    "target_families": ("multi_crossing", "local_multiplicity", "tangential_edge_transfer"),
}


class TraceSlotBranch(nn.Module):
    """Exit-only branch over frozen P065 frame vectors and anonymous set slots."""

    def __init__(self, exit_expert: live.SceneCrossingModel) -> None:
        super().__init__()
        self.trace_temporal = nn.ModuleList(
            live.CausalConvBlock(live.PERSON_EMBED_DIM, dilation)
            for dilation in PROTOCOL["trace_dilations"]
        )
        trace_dim = len(live.CAMERA_ROLES) * live.PERSON_SET_SLOTS * live.PERSON_EMBED_DIM
        self.trace_project = nn.Linear(trace_dim, live.JOINT_DIM)
        nn.init.zeros_(self.trace_project.weight)
        nn.init.zeros_(self.trace_project.bias)
        self.exit_temporal = deepcopy(exit_expert.temporal).requires_grad_(False)
        self.exit_head = deepcopy(exit_expert.head).requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.exit_temporal.eval()
        self.exit_head.eval()
        return self

    def forward(self, frame: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        # frame [B,T,64], slots [B,T,C,S,32]. Slot queries are fixed learned
        # anonymous queries; person row order is not used as trace identity.
        batch, steps, cameras, slot_count, dim = slots.shape
        value = slots.permute(0, 2, 3, 4, 1).reshape(
            batch * cameras * slot_count, dim, steps
        )
        for block in self.trace_temporal:
            value = block(value)
        value = value.reshape(batch, cameras, slot_count, dim, steps)
        value = value.permute(0, 4, 1, 2, 3).reshape(batch, steps, -1)
        hidden = (frame + self.trace_project(value)).transpose(1, 2)
        for block in self.exit_temporal:
            hidden = block(hidden)
        hidden = hidden.transpose(1, 2)
        return self.exit_head(hidden).reshape(
            *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )[..., 1, :]


class CachedRow(dict):
    pass


def _build(split: str, *, train: bool) -> list[training.SceneCrossingExample]:
    prefix = "train" if train else "dev"
    return training.build_examples(
        split=f"multiplicity-trace-preservation-{split}",
        scale=float(PROTOCOL[f"{prefix}_scale"]),
        seed=int(PROTOCOL[f"{prefix}_seed"]),
        multi_crossing=int(PROTOCOL[f"{prefix}_multi_crossing"]),
        continuous_stream=int(PROTOCOL[f"{prefix}_continuous_stream"]),
        local_multiplicity=int(PROTOCOL[f"{prefix}_local_multiplicity"]),
        handoff_robustness=int(PROTOCOL[f"{prefix}_handoff_robustness"]),
        dense_crowd=int(PROTOCOL[f"{prefix}_dense_crowd"]),
        tangential_edge_transfer=int(PROTOCOL[f"{prefix}_tangential_edge_transfer"]),
        source_fps_values=PROTOCOL["source_fps"],
        dataset_workers=recommended_dataset_workers(),
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _preservation_mode(example: training.SceneCrossingExample) -> torch.Tensor:
    mode = torch.full(
        (len(example.timestamps_ms),),
        training.SOURCE_PRESERVATION_FULL,
        dtype=torch.uint8,
    )
    if example.family in PROTOCOL["target_families"] and example.truth_events:
        editable = (
            (example.event_labels[:, 1, :] > 0.0)
            & (example.event_supervision_mask[:, 1, :] > 0.0)
        ).any(dim=-1)
        mode[editable] = training.SOURCE_PRESERVATION_NONE
    return mode


@torch.inference_mode()
def _encode(
    base: live.SceneCrossingDirectionalModel,
    examples: Sequence[training.SceneCrossingExample],
) -> list[CachedRow]:
    base = base.cpu().eval()
    expert = base.exit_expert
    rows: list[CachedRow] = []
    started = time.perf_counter()
    for index, example in enumerate(examples):
        people = example.people.unsqueeze(0)
        mask = example.people_mask.unsqueeze(0)
        meta = example.camera_meta.unsqueeze(0)
        encoded = expert.person(people)
        slots = expert.person_set(encoded, mask)[0].cpu()
        frame = expert._pool_frame(encoded, mask, meta)[0].cpu()
        teacher = base(people, mask, meta, example.lifecycle_events.unsqueeze(0))[0].cpu()
        rows.append(CachedRow(
            world=example.world_id,
            family=example.family,
            frame=frame,
            slots=slots,
            teacher=teacher,
            targets=example.event_labels.cpu(),
            supervision=example.event_supervision_mask.cpu(),
            weights=torch.full(
                (len(example.timestamps_ms),),
                training.HARD_NEGATIVE_SEQUENCE_WEIGHT if not example.truth_events else 1.0,
                dtype=torch.float32,
            ),
            mode=_preservation_mode(example),
        ))
        if (index + 1) % 32 == 0 or index + 1 == len(examples):
            print(json.dumps({
                "phase": "trace_encode", "completed": index + 1,
                "total": len(examples), "seconds": round(time.perf_counter() - started, 3),
            }), flush=True)
    return rows


def _batches(rows: Sequence[CachedRow], order: Sequence[int], *, batch_size: int):
    for start in range(0, len(order), batch_size):
        selected = [rows[index] for index in order[start:start + batch_size]]
        lengths = torch.tensor([len(row["frame"]) for row in selected], dtype=torch.long)
        pad = lambda key: torch.nn.utils.rnn.pad_sequence(
            [row[key] for row in selected], batch_first=True
        )
        yield {
            "frame": pad("frame"),
            "slots": pad("slots"),
            "teacher": pad("teacher"),
            "targets": pad("targets"),
            "supervision": pad("supervision"),
            "weights": pad("weights"),
            "mode": pad("mode"),
            "valid": torch.arange(int(lengths.max()))[None, :] < lengths[:, None],
        }


def _loss(
    branch: TraceSlotBranch,
    batch: dict[str, torch.Tensor],
    *,
    positive_weights: torch.Tensor,
    weighted: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    frame = batch["frame"].to(device)
    slots = batch["slots"].to(device)
    teacher = batch["teacher"].to(device)
    targets = batch["targets"].to(device)
    supervision = batch["supervision"].to(device)
    weights = batch["weights"].to(device)
    valid = batch["valid"].to(device)
    mode = batch["mode"].to(device)
    exit_logits = branch(frame, slots)
    focal = training._event_focal_loss(
        exit_logits[valid],
        targets[..., 1, :][valid],
        positive_weights=positive_weights,
        sample_weights=(weights[valid, None] if weighted else None),
        supervision_mask=supervision[..., 1, :][valid],
    )
    preservation = training._source_preservation_kl(
        exit_logits.unsqueeze(-2),
        teacher[..., 1, :].unsqueeze(-2),
        preservation_mode=mode,
    )
    return focal, preservation


@torch.inference_mode()
def _dev_loss(
    branch: TraceSlotBranch,
    rows: Sequence[CachedRow],
    *,
    positive_weights: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    branch.eval()
    focal_sum = preservation_sum = 0.0
    batches = 0
    for batch in _batches(rows, list(range(len(rows))), batch_size=int(PROTOCOL["batch_size"])):
        focal, preservation = _loss(
            branch, batch, positive_weights=positive_weights,
            weighted=False, device=device,
        )
        focal_sum += float(focal)
        preservation_sum += float(preservation)
        batches += 1
    focal = focal_sum / max(1, batches)
    preservation = preservation_sum / max(1, batches)
    return {
        "focal": focal,
        "preservation": preservation,
        "objective": focal + float(PROTOCOL["source_preservation_weight"]) * preservation,
    }


@torch.inference_mode()
def _candidate_logits(
    branch: TraceSlotBranch,
    rows: Sequence[CachedRow],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    branch.eval()
    output = []
    for row in rows:
        exit_logits = branch(
            row["frame"].unsqueeze(0).to(device),
            row["slots"].unsqueeze(0).to(device),
        )[0].cpu()
        logits = row["teacher"].clone()
        logits[..., 1, :] = exit_logits
        output.append(logits)
    return output


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    confusion = metrics["confusion"]
    return {
        "tp": int(confusion["tp"]), "fp": int(confusion["fp"]), "fn": int(confusion["fn"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "f1": float(metrics["f1"]),
        "by_family": {
            family: {key: int(value) for key, value in row.items() if key in {"tp", "fp", "fn"}}
            for family, row in metrics.get("by_family", {}).items()
        },
    }


def _family_error(summary: dict[str, Any], family: str) -> int:
    row = summary.get("by_family", {}).get(family, {})
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _acceptance(base: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "overall_tp_nonregression": candidate["tp"] >= base["tp"],
        "overall_fp_nonregression": candidate["fp"] <= base["fp"],
        "overall_fn_nonregression": candidate["fn"] <= base["fn"],
        "duplicates_nonregression": candidate["duplicates"] <= base["duplicates"],
        "wrong_direction_nonregression": candidate["wrong_direction"] <= base["wrong_direction"],
    }
    for family in (
        "dense_crowd", "continuous_stream", "local_multiplicity",
        "multi_crossing", "tangential_edge_transfer",
    ):
        checks[f"{family}_fp_plus_fn_nonregression"] = (
            _family_error(candidate, family) <= _family_error(base, family)
        )
    base_close = sum(
        int(base.get("by_family", {}).get(family, {}).get("tp", 0))
        for family in ("multi_crossing", "local_multiplicity")
    )
    candidate_close = sum(
        int(candidate.get("by_family", {}).get(family, {}).get("tp", 0))
        for family in ("multi_crossing", "local_multiplicity")
    )
    base_tangential = int(base.get("by_family", {}).get("tangential_edge_transfer", {}).get("tp", 0))
    candidate_tangential = int(candidate.get("by_family", {}).get("tangential_edge_transfer", {}).get("tp", 0))
    checks["target_strict_gain"] = (
        candidate_close > base_close or candidate_tangential > base_tangential
    )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "target": {
            "close_tp": [base_close, candidate_close],
            "tangential_tp": [base_tangential, candidate_tangential],
        },
    }


def _architecture_proof(
    base: live.SceneCrossingDirectionalModel,
    branch: TraceSlotBranch,
) -> dict[str, Any]:
    torch.manual_seed(424242)
    people = torch.randn(2, 24, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM)
    mask = torch.rand(2, 24, len(live.CAMERA_ROLES), live.MAX_PEOPLE) > 0.25
    meta = torch.randn(2, 24, len(live.CAMERA_ROLES), live.CAMERA_META_DIM)
    expert = base.exit_expert.eval()
    with torch.inference_mode():
        encoded = expert.person(people)
        slots = expert.person_set(encoded, mask)
        frame = expert._pool_frame(encoded, mask, meta)
        reference = base(people, mask, meta)
        exit_logits = branch(frame, slots)
        initial = reference.clone()
        initial[..., 1, :] = exit_logits
        parity = float((reference - initial).abs().max())
        permutation = torch.randperm(live.MAX_PEOPLE)
        shuffled_encoded = expert.person(people[..., permutation, :])
        shuffled_slots = expert.person_set(shuffled_encoded, mask[..., permutation])
        shuffled_frame = expert._pool_frame(shuffled_encoded, mask[..., permutation], meta)
        shuffled_exit = branch(shuffled_frame, shuffled_slots)
        permutation_error = float((exit_logits - shuffled_exit).abs().max())
    return {
        "epoch0_max_abs_error": parity,
        "person_permutation_max_abs_error": permutation_error,
        "entry_function": "P048/P065 entry logits copied unchanged from frozen teacher",
        "identity_features": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    print_resource_summary()
    if not FREEZE.is_file():
        raise FileNotFoundError(f"frozen protocol missing: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["source"]["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("trace-preservation helper changed after protocol freeze")
    if freeze["production_baseline"]["sha256"] != sha256_file(SOURCE):
        raise RuntimeError("P065 source changed after protocol freeze")
    if args.prepare_only:
        print(json.dumps(freeze, indent=2, sort_keys=True))
        return
    if RESULT.exists() or CHECKPOINT.exists():
        raise FileExistsError("refusing to overwrite trace-preservation smoke artifacts")

    owners = source_bindings(scored_runtime_only=True)
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 directional model required")
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    started = time.perf_counter()
    with exclusive_heavy_job(ROOT, action="multiplicity-trace-preservation-smoke"):
        train_examples = _build("train", train=True)
        dev_examples = _build("dev", train=False)
        if owners != source_bindings(scored_runtime_only=True):
            raise RuntimeError("Passage scored source changed during dataset generation")
        train_rows = _encode(base, train_examples)
        dev_rows = _encode(base, dev_examples)
        branch = TraceSlotBranch(base.exit_expert).to(device)
        proof = _architecture_proof(base, branch.cpu())
        if proof["epoch0_max_abs_error"] != 0.0 or proof["person_permutation_max_abs_error"] > 1e-6:
            raise AssertionError(proof)
        branch = branch.to(device)
        trainable = [parameter for parameter in branch.parameters() if parameter.requires_grad]
        trainable_names = [name for name, parameter in branch.named_parameters() if parameter.requires_grad]
        if not trainable_names or any(name.startswith(("exit_temporal.", "exit_head.")) for name in trainable_names):
            raise AssertionError(trainable_names)
        positive_weights = training._event_positive_weights(train_examples)[1].to(device)
        optimizer = torch.optim.AdamW(
            trainable,
            lr=float(PROTOCOL["learning_rate"]),
            weight_decay=float(PROTOCOL["weight_decay"]),
        )
        initial = _dev_loss(branch, dev_rows, positive_weights=positive_weights, device=device)
        best_epoch = 0
        best_objective = initial["objective"]
        best_state = deepcopy({
            name: value.detach().cpu()
            for name, value in branch.state_dict().items()
            if name.startswith(("trace_temporal.", "trace_project."))
        })
        history = [{"epoch": 0, **initial}]
        rng = random.Random(int(PROTOCOL["model_seed"]))
        for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
            order = list(range(len(train_rows)))
            rng.shuffle(order)
            branch.train()
            train_sum = 0.0
            batch_count = 0
            for batch in _batches(train_rows, order, batch_size=int(PROTOCOL["batch_size"])):
                focal, preservation = _loss(
                    branch, batch, positive_weights=positive_weights,
                    weighted=True, device=device,
                )
                loss = focal + float(PROTOCOL["source_preservation_weight"]) * preservation
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("non-finite trace-preservation loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 2.0, error_if_nonfinite=True)
                optimizer.step()
                train_sum += float(loss.detach())
                batch_count += 1
            dev = _dev_loss(branch, dev_rows, positive_weights=positive_weights, device=device)
            row = {"epoch": epoch, "train_objective": train_sum / max(1, batch_count), **dev}
            history.append(row)
            if dev["objective"] < best_objective - 1e-12:
                best_epoch = epoch
                best_objective = dev["objective"]
                best_state = deepcopy({
                    name: value.detach().cpu()
                    for name, value in branch.state_dict().items()
                    if name.startswith(("trace_temporal.", "trace_project."))
                })
            print(json.dumps({"phase": "trace_train", "best_epoch": best_epoch, **row}), flush=True)
        current = branch.state_dict()
        current.update(best_state)
        branch.load_state_dict(current)
        branch.eval()
        baseline_logits = [row["teacher"] for row in dev_rows]
        candidate_logits = _candidate_logits(branch, dev_rows, device=device)
        baseline_metrics = training._evaluate_logits(
            dev_examples, baseline_logits, thresholds=thresholds, peak_prominence=prominence,
        )
        candidate_metrics = training._evaluate_logits(
            dev_examples, candidate_logits, thresholds=thresholds, peak_prominence=prominence,
        )
        baseline = _compact(baseline_metrics)
        candidate = _compact(candidate_metrics)
        acceptance = _acceptance(baseline, candidate)
        checkpoint = {
            "schema_version": 1,
            "kind": "passage_anonymous_trace_slot_smoke_checkpoint",
            "synthetic_only": True,
            "source_model_sha256": source_sha,
            "protocol": PROTOCOL,
            "selected_epoch": best_epoch,
            "branch_state_dict": best_state,
            "architecture_proof": proof,
        }
        torch.save(checkpoint, CHECKPOINT)

    if owners != source_bindings(scored_runtime_only=True):
        raise RuntimeError("Passage scored source changed during trace-preservation smoke")
    result = {
        "schema_version": 1,
        "kind": "passage_anonymous_trace_slot_preservation_smoke",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "decision": "eligible_for_fresh_holdout" if acceptance["pass"] else "reject_before_holdout",
        "freeze": {"path": str(FREEZE.relative_to(ROOT)), "sha256": sha256_file(FREEZE)},
        "source_model_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "device": str(device),
        "architecture_proof": proof,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "trainable_parameter_names": trainable_names,
        "train_summary": training._summary(train_examples),
        "dev_summary": training._summary(dev_examples),
        "selected_epoch": best_epoch,
        "selected_dev_objective": best_objective,
        "history": history,
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "acceptance": acceptance,
        "seconds": time.perf_counter() - started,
        "policy": "Fresh synthetic smoke only. Installed decoder fixed. No threshold rescue, no holdout unless this predeclared gate passes, and no reviewed-real replay before all synthetic gates pass.",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": result["decision"],
        "selected_epoch": best_epoch,
        "baseline": baseline,
        "candidate": candidate,
        "acceptance": acceptance,
        "result": str(RESULT),
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
