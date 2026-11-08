"""Train P065 echo invariance with supervised genuine-crossing preservation.

The first causal adapter erased many false echo pulses but also one supported
true exit. This distinct objective protects source-supported physical exit
centers on clean, echo and broad examples. Reuse only the consumed v1 TRAIN
population; validation and independent seeds are new and precommitted.
No reviewed-real data is used for fitting or selection.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping

import torch
from torch.nn import functional as F

from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.echo_exit_relearn import run as worlds
from pipeline.passage.experiment.echo_invariance_student import run as v1
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "echo-true-positive-preservation-v2-freeze-20261108.json"
RESULT = RECEIPTS / "echo-true-positive-preservation-v2-result-20261108.json"
RUN_STATE = ROOT / "pipeline/passage/experiment/echo_true_positive_preservation/output/run-state.json"
SELECTED = ROOT / "pipeline/passage/experiment/echo_true_positive_preservation/output/selected-v2.pt"
DATE = "2026-11-08"
PROTOCOL = {
    "reuse_train_population": "echo-invariance-v1-train-only",
    "dev_broad_seed": 2026134702,
    "dev_echo_seed": 2026134712,
    "independent_broad_seed": 2026134703,
    "independent_echo_seed": 2026134713,
    "model_seed": 2026134721,
    "dev_broad_counts": v1.PROTOCOL["dev_broad_counts"],
    "independent_broad_counts": v1.PROTOCOL["independent_broad_counts"],
    "dev_echo_worlds": 192,
    "independent_echo_worlds": 192,
    "epochs": 18,
    "batch_pairs": 6,
    "learning_rate": 0.0006,
    "ghost_teacher_discrepancy_weight": 16.0,
    "clean_preservation_weight": 2.0,
    "broad_preservation_weight": 2.0,
    "ghost_supported_positive_weight": 0.2,
    "broad_supported_positive_weight": 0.1,
    "positive_definition": "event_labels >=1.0 - 1e-6 AND anonymous event_supervision_mask >0.5",
    "min_dev_ghost_fp_reduction": 2,
    "min_independent_ghost_fp_reduction": 2,
    "min_dev_ghost_baseline_fp": 3,
    "min_ghosts_per_pattern": 20,
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": base.SOURCE,
        "v1_adapter_and_scorer": Path(v1.__file__),
        "v1_negative_result": RECEIPTS / "echo-invariance-student-v1-result-20261108.json",
        "train_generator": Path(worlds.__file__),
        "scoring": ROOT / "pipeline/passage/training/scene_crossing.py",
        "source_tapes": ROOT / "pipeline/passage/training/train.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base._write_json(path, payload)


def _positive_centers(logits: torch.Tensor, cached: v1.Cached, device: torch.device) -> torch.Tensor:
    """Only reinforce truly supervised event centers; never label a gap positive."""
    target = cached.example.event_labels[:, 1, :].to(device)
    visible = cached.example.event_supervision_mask[:, 1, :].to(device)
    mask = (target >= 1.0 - 1e-6) & (visible > 0.5)
    return F.softplus(-logits[mask]).mean() if bool(mask.any()) else logits.sum() * 0.0


def freeze() -> dict[str, Any]:
    if any(p.exists() for p in (FREEZE, RESULT, RUN_STATE, SELECTED)):
        raise RuntimeError("v2 already frozen or started")
    old_result = json.loads(_sources()["v1_negative_result"].read_text(encoding="utf-8"))
    if old_result.get("decision") != "reject_echo_invariance_student_before_independent":
        raise RuntimeError("v1 source did not establish the expected protected recall failure")
    payload = {
        "schema_version": 1, "kind": "passage_echo_true_positive_preservation_v2_freeze",
        "date": DATE, "status": "frozen_before_new_validation_synthetic_generation",
        "question": "Can physical source-supported crossing supervision protect v1's lost genuine events while maintaining its large ghost-FP reduction?",
        "architecture": "Exactly v1 zero-initialized 33k parameter causal exit residual on frozen P065 hidden features; no runtime veto.",
        "change": "Add supervised exit-center preservation on paired ghost streams and broad controls; all other v1 data paths remain frozen.",
        "training_overlap_policy": "v1 consumed train data may be reused for fitting, but v1 validation is forbidden for model selection; new validation/independent seeds are disjoint.",
        "protocol": PROTOCOL,
        "validation_gate": "Keep overall TP, FP, duplicates, wrong directions and each protected family nonregressing; remove at least 2 ghost FP without losing ghost TP.",
        "independent_gate": "Only open after selecting and freezing a validation winner; never tune or choose an epoch on independent or real.",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> dict[str, Any]:
    receipt = json.loads(FREEZE.read_text(encoding="utf-8"))
    if receipt["protocol"] != PROTOCOL or any(receipt["sources"].get(n) != sha256_file(p) for n, p in _sources().items()):
        raise RuntimeError("frozen v2 contract changed")
    return receipt


def _new_dataset(split: str) -> tuple[list[training.SceneCrossingExample], list[training.SceneCrossingExample], dict]:
    broad = worlds._broad(
        f"echo-positive-v2-{split}-broad", PROTOCOL[f"{split}_broad_seed"],
        PROTOCOL[f"{split}_broad_counts"],
    )
    echoes, population = worlds._echo(
        f"echo-positive-v2-{split}-echo", PROTOCOL[f"{split}_echo_seed"],
        PROTOCOL[f"{split}_echo_worlds"],
    )
    return broad, echoes, {"broad_worlds": len(broad), "paired_echo_worlds": len(echoes) // 2,
                            "population": population}


def _train(adapter: v1.CausalScoreDenoiser, broad: list[v1.Cached], pairs: list[v1.Cached],
           dev: list[v1.Cached], dev_ghost: list[v1.Cached],
           baseline: Mapping[str, Any], ghost_base: Mapping[str, Any],
           thresholds: tuple[tuple[float, float], ...], prominence: float,
           device: torch.device) -> tuple[int, list[dict[str, Any]], dict[str, torch.Tensor]]:
    if len(pairs) % 2 or not pairs or not broad:
        raise RuntimeError("v2 requires matched pairs and broad controls")
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=PROTOCOL["learning_rate"], weight_decay=0.001)
    saved = {n: p.detach().cpu().clone() for n, p in adapter.state_dict().items()}
    best_epoch, best_key = 0, v1._key(baseline, baseline, ghost_base, ghost_base)
    history = []
    order = list(range(len(pairs) // 2))

    def distill(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor | float = 1.0):
        return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weights).mean()

    for epoch in range(1, PROTOCOL["epochs"] + 1):
        random.Random(PROTOCOL["model_seed"] + epoch).shuffle(order)
        adapter.train()
        total_loss = 0.0
        for first in range(0, len(order), PROTOCOL["batch_pairs"]):
            indices = order[first:first + PROTOCOL["batch_pairs"]]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for batch_offset, pair_index in enumerate(indices):
                clean, ghost = pairs[2 * pair_index:2 * pair_index + 2]
                if not torch.equal(clean.example.timestamps_ms, ghost.example.timestamps_ms):
                    raise RuntimeError("v2 paired truth timing differs")
                residual = adapter(torch.stack((clean.feature, ghost.feature)).to(device))
                clean_baseline = clean.logits[:, 1, :].to(device)
                ghost_baseline = ghost.logits[:, 1, :].to(device)
                clean_target = torch.sigmoid(clean_baseline).detach()
                mismatch = (torch.sigmoid(ghost_baseline) - clean_target).abs().detach()
                ghost_scores = ghost_baseline + residual[1]
                ghost_loss = distill(
                    ghost_scores, clean_target,
                    1.0 + PROTOCOL["ghost_teacher_discrepancy_weight"] * mismatch,
                )
                clean_loss = distill(clean_baseline + residual[0], clean_target)

                ordinary = broad[(first + batch_offset + epoch) % len(broad)]
                broad_baseline = ordinary.logits[:, 1, :].to(device)
                broad_scores = broad_baseline + adapter(ordinary.feature.unsqueeze(0).to(device))[0]
                broad_loss = distill(broad_scores, torch.sigmoid(broad_baseline).detach())
                # Sparse physical positives are used only if the existing
                # camera-evidence supervision says the event is observable.
                positive_ghost = _positive_centers(ghost_scores, ghost, device)
                positive_broad = _positive_centers(broad_scores, ordinary, device)
                losses.append(
                    ghost_loss
                    + PROTOCOL["clean_preservation_weight"] * clean_loss
                    + PROTOCOL["broad_preservation_weight"] * broad_loss
                    + PROTOCOL["ghost_supported_positive_weight"] * positive_ghost
                    + PROTOCOL["broad_supported_positive_weight"] * positive_broad
                )
            batch = torch.stack(losses).mean()
            batch.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            optimizer.step()
            total_loss += float(batch.detach()) * len(indices)

        current = v1._score(dev, v1._corrected_logits(adapter, dev, device), thresholds, prominence)
        current_ghost = v1._score(
            dev_ghost, v1._corrected_logits(adapter, dev_ghost, device), thresholds, prominence,
        )
        selection_key = v1._key(baseline, current, ghost_base, current_ghost)
        gate = v1._gate(
            baseline, current, ghost_base, current_ghost,
            min_ghost_fp_gain=PROTOCOL["min_dev_ghost_fp_reduction"],
        )
        row = {
            "epoch": epoch, "train_loss": total_loss / len(order),
            "selection_key": list(selection_key),
            "overall": {name: base._compact(current)[name] for name in ("tp", "fp", "fn", "duplicates", "wrong_direction")},
            "ghost": {name: base._compact(current_ghost)[name] for name in ("tp", "fp", "fn", "duplicates", "wrong_direction")},
            "passed": gate["pass"],
        }
        history.append(row)
        print(json.dumps({"phase": "epoch", **row}), flush=True)
        if selection_key < best_key:
            best_epoch, best_key = epoch, selection_key
            saved = {n: p.detach().cpu().clone() for n, p in adapter.state_dict().items()}
    adapter.load_state_dict(saved)
    return best_epoch, history, saved


def run() -> dict[str, Any]:
    _verify()
    if any(p.exists() for p in (RESULT, RUN_STATE, SELECTED)):
        raise RuntimeError("v2 trial already started")
    if not torch.cuda.is_available():
        raise RuntimeError("v2 requires laptop CUDA")
    configure_development_environment()
    lower_current_process_priority()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(PROTOCOL["model_seed"])
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")

    with exclusive_heavy_job(ROOT, action="echo-true-positive-preservation-v2"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_old_train_new_validation"})
        train_broad, train_pairs, train_info = v1._dataset("train")
        dev_broad, dev_pairs, dev_info = _new_dataset("dev")
        _verify()
        source, metadata, digest = base._source_model()
        source.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(x) for x in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "caching_frozen_p065", "train": train_info, "validation": dev_info})
        broad = v1._cache(source, train_broad, device)
        pairs = v1._cache(source, train_pairs, device)
        validation = v1._cache(source, [*dev_broad, *dev_pairs], device)
        validation_ghost = [row for row in validation if row.example.family.endswith("_ghost")]
        baseline = v1._score(validation, [row.logits for row in validation], thresholds, prominence)
        baseline_ghost = v1._score(
            validation_ghost, [row.logits for row in validation_ghost], thresholds, prominence,
        )
        def positive_count(rows: list[v1.Cached]) -> int:
            return sum(int((
                (row.example.event_labels[:, 1, :] >= 1.0 - 1e-6)
                & (row.example.event_supervision_mask[:, 1, :] > 0.5)
            ).sum().item()) for row in rows)

        positive_controls = {
            "train_ghost_supported_positive_centers": positive_count(pairs[1::2]),
            "train_broad_supported_positive_centers": positive_count(broad),
        }
        eligible = (
            positive_controls["train_ghost_supported_positive_centers"] > 0
            and positive_controls["train_broad_supported_positive_centers"] > 0
            and baseline_ghost["confusion"]["fp"] >= PROTOCOL["min_dev_ghost_baseline_fp"]
            and all(dev_info["population"][pattern]["ghosts"] >= PROTOCOL["min_ghosts_per_pattern"]
                    for pattern in worlds.ECHO_PATTERNS)
        )
        result: dict[str, Any] = {
            "schema_version": 1, "kind": "passage_echo_true_positive_preservation_v2_result",
            "date": DATE, "freeze_sha256": sha256_file(FREEZE), "source_p065_sha256": digest,
            "training_population": train_info, "validation_population": dev_info,
            "positive_controls": positive_controls,
            "baseline": base._compact(baseline), "baseline_ghost": base._compact(baseline_ghost),
            "data_policy": "v1 train only; newly frozen v2 validation; real and independent unopened",
            "production_action": "none_P065_retained",
        }
        if not eligible:
            result.update(decision="invalid_v2_positive_or_validation_population", independent_generated=False)
            _write(RESULT, result)
            RUN_STATE.unlink(missing_ok=True)
            return result

        adapter = v1.CausalScoreDenoiser().to(device)
        _write(RUN_STATE, {"date": DATE, "stage": "training_positive_protected_adapter", "positive_controls": positive_controls})
        epoch, history, state = _train(
            adapter, broad, pairs, validation, validation_ghost,
            baseline, baseline_ghost, thresholds, prominence, device,
        )
        candidate = v1._score(
            validation, v1._corrected_logits(adapter, validation, device), thresholds, prominence,
        )
        candidate_ghost = v1._score(
            validation_ghost, v1._corrected_logits(adapter, validation_ghost, device), thresholds, prominence,
        )
        gate = v1._gate(
            baseline, candidate, baseline_ghost, candidate_ghost,
            min_ghost_fp_gain=PROTOCOL["min_dev_ghost_fp_reduction"],
        )
        result.update(
            selected_epoch=epoch, history=history,
            candidate=base._compact(candidate), candidate_ghost=base._compact(candidate_ghost),
            validation_gate=gate,
        )
        if epoch <= 0 or not gate["pass"]:
            result.update(
                decision="reject_positive_protected_echo_adapter_before_independent",
                independent_generated=False,
                next_action="Do not retune on v2 validation. Event-center protection alone cannot safely resolve echo and true close crossings using these frozen pooled features.",
            )
            _write(RESULT, result)
            RUN_STATE.unlink(missing_ok=True)
            return result

        # Freeze the exact model bytes before opening independent synthetic data.
        SELECTED.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "architecture": "positive-protected-causal-score-denoiser-v2",
            "source_p065_sha256": digest, "freeze_sha256": sha256_file(FREEZE),
            "state_dict": state,
        }, SELECTED)
        checkpoint_hash = sha256_file(SELECTED)
        _write(RUN_STATE, {"date": DATE, "stage": "validation_selected_before_independent", "checkpoint_sha256": checkpoint_hash})
        independent_broad, independent_echo, independent_info = _new_dataset("independent")
        independent_rows = v1._cache(source, [*independent_broad, *independent_echo], device)
        independent_ghost = [row for row in independent_rows if row.example.family.endswith("_ghost")]
        before = v1._score(independent_rows, [row.logits for row in independent_rows], thresholds, prominence)
        before_ghost = v1._score(independent_ghost, [row.logits for row in independent_ghost], thresholds, prominence)
        after = v1._score(independent_rows, v1._corrected_logits(adapter, independent_rows, device), thresholds, prominence)
        after_ghost = v1._score(independent_ghost, v1._corrected_logits(adapter, independent_ghost, device), thresholds, prominence)
        independent_gate = v1._gate(
            before, after, before_ghost, after_ghost,
            min_ghost_fp_gain=PROTOCOL["min_independent_ghost_fp_reduction"],
        )
        result.update(
            decision=("supports_candidate_for_runtime_parity_and_reviewed_real" if independent_gate["pass"]
                      else "reject_positive_protected_adapter_on_independent"),
            independent_generated=True, independent_population=independent_info,
            independent_baseline=base._compact(before), independent_baseline_ghost=base._compact(before_ghost),
            independent_candidate=base._compact(after), independent_candidate_ghost=base._compact(after_ghost),
            independent_gate=independent_gate, checkpoint_sha256=checkpoint_hash,
            next_action="If accepted, prove causal incremental parity, then run reviewed-real regression. Never deploy from synthetic-only evidence.",
        )
        _write(RESULT, result)
        RUN_STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--freeze", action="store_true")
    option.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
