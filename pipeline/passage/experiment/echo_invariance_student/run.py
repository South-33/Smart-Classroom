"""Train an additive causal event denoiser against paired synthetic echoes.

This trial tests a new representation and loss, not a post-settlement veto.
P065 stays frozen; an initially zero residual reads only its anonymous exit
hidden state and event scores. Paired clean/echo examples have identical
physical truth. Unchanged broad and true-double controls protect recall.
No new checkpoint is eligible for deployment without independent gates.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.echo_exit_relearn import run as old
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "echo-invariance-student-v1-freeze-20261108.json"
RESULT = RECEIPTS / "echo-invariance-student-v1-result-20261108.json"
RUN_STATE = ROOT / "pipeline/passage/experiment/echo_invariance_student/output/run-state.json"
SELECTED = ROOT / "pipeline/passage/experiment/echo_invariance_student/output/selected-v1.pt"
DATE = "2026-11-08"
PROTOCOL = {
    "train_broad_seed": 2026134601,
    "dev_broad_seed": 2026134602,
    "independent_broad_seed": 2026134603,
    "train_echo_seed": 2026134611,
    "dev_echo_seed": 2026134612,
    "independent_echo_seed": 2026134613,
    "model_seed": 2026134621,
    "train_broad_counts": {
        "dense_crowd": 32, "local_multiplicity": 48, "multi_crossing": 24,
        "continuous_stream": 12, "handoff_robustness": 8, "tangential_edge_transfer": 12,
    },
    "dev_broad_counts": {
        "dense_crowd": 24, "local_multiplicity": 24, "multi_crossing": 12,
        "continuous_stream": 8, "handoff_robustness": 4, "tangential_edge_transfer": 8,
    },
    "independent_broad_counts": {
        "dense_crowd": 32, "local_multiplicity": 48, "multi_crossing": 24,
        "continuous_stream": 12, "handoff_robustness": 8, "tangential_edge_transfer": 12,
    },
    "train_echo_worlds": 288,
    "dev_echo_worlds": 192,
    "independent_echo_worlds": 192,
    "adapter_input": "frozen_exit_hidden_96_plus_original_exit_logits_2",
    "adapter_width": 48,
    "adapter_dilations": [1, 2, 4, 8],
    "epochs": 18,
    "batch_pairs": 6,
    "learning_rate": 0.0008,
    "teacher_ghost_discrepancy_weight": 16.0,
    "clean_preservation_weight": 2.0,
    "broad_preservation_weight": 2.0,
    "minimum_dev_ghost_fp_reduction": 2,
    "minimum_independent_ghost_fp_reduction": 2,
    "minimum_dev_ghost_baseline_fp": 3,
    "min_ghosts_per_pattern": 20,
}
PROTECTED = (
    "dense_crowd", "local_multiplicity", "multi_crossing", "continuous_stream",
    "handoff_robustness", "tangential_edge_transfer",
    *(f"echo_{pattern}_clean" for pattern in old.ECHO_PATTERNS),
    "echo_local_double_exit_ghost", "echo_local_exit_single_confuser_ghost",
    "echo_local_dual_passby_ghost",
)


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": base.SOURCE,
        "previous_echo_trainer": Path(old.__file__),
        "reproduced_failure": RECEIPTS / "causal-logit-support-counterfactual-v1-result-20261108.json",
        "scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
        "scene": ROOT / "pipeline/passage/scene_crossing.py",
        "generator": ROOT / "pipeline/passage/training/train.py",
        "echo_generator": ROOT / "pipeline/passage/experiment/post_crossing_detector_echo/run.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base._write_json(path, payload)


class CausalScoreDenoiser(nn.Module):
    """Small causal adapter, initially exactly equivalent to P065."""

    def __init__(self) -> None:
        super().__init__()
        width = PROTOCOL["adapter_width"]
        self.project = nn.Sequential(nn.Linear(live.JOINT_DIM + 2, width), nn.ReLU())
        self.temporal = nn.ModuleList([
            live.CausalConvBlock(width, dilation) for dilation in PROTOCOL["adapter_dilations"]
        ])
        self.out = nn.Linear(width, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hidden_and_scores: torch.Tensor) -> torch.Tensor:
        value = self.project(hidden_and_scores).transpose(1, 2)
        for block in self.temporal:
            value = block(value)
        return self.out(value.transpose(1, 2))


@dataclass(frozen=True)
class Cached:
    example: training.SceneCrossingExample
    feature: torch.Tensor
    logits: torch.Tensor


def _smoke() -> dict[str, Any]:
    adapter = CausalScoreDenoiser().eval()
    tensor = torch.randn(2, 40, live.JOINT_DIM + 2, generator=torch.Generator().manual_seed(2026134690))
    with torch.no_grad():
        output = adapter(tensor)
    if output.shape != (2, 40, 2) or output.abs().max().item() != 0.0:
        raise RuntimeError("zero-residual P065 invariance failed")
    return {"initial_residual_max_abs": float(output.abs().max()),
            "trainable_parameters": sum(p.numel() for p in adapter.parameters())}


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED)):
        raise RuntimeError("trial already frozen or started")
    diagnosis = json.loads(_sources()["reproduced_failure"].read_text(encoding="utf-8"))
    if diagnosis.get("causal_hypothesis") != "neural_score_sufficient":
        raise RuntimeError("counterfactual did not identify a neural duplicate mechanism")
    payload = {
        "schema_version": 1, "kind": "passage_echo_invariance_student_v1_freeze", "date": DATE,
        "status": "frozen_before_synthetic_train_and_validation_generation",
        "question": "Can a causal anonymous neural residual erase detector-echo event pulses without erasing genuine close crossings?",
        "architecture": "P065 frozen, 98D hidden-and-logit input, four 48D causal blocks, two residual exit scores initialized at zero. No event veto or support modifications.",
        "objective": "Distill clean P065 scores to matched ghost streams, emphasize teacher changes and preserve unmodified clean and broad streams.",
        "protocol": PROTOCOL,
        "gate": "Keep overall and each protected family TP/FP/FN nonregressing, duplicates and wrong-direction nonincreasing; remove >=2 ghost FP before independent test.",
        "independent_policy": "Unopened until a frozen validation-selected adapter passes all event gates. No reselection or training on independent or reviewed real.",
        "technical_smoke": _smoke(),
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL or any(frozen["sources"].get(n) != sha256_file(p) for n, p in _sources().items()):
        raise RuntimeError("trial differs from frozen protocol")
    return frozen


def _dataset(split: str) -> tuple[list[training.SceneCrossingExample], list[training.SceneCrossingExample], dict[str, Any]]:
    broad = old._broad(
        f"echo-invariance-v1-{split}-broad", PROTOCOL[f"{split}_broad_seed"],
        PROTOCOL[f"{split}_broad_counts"],
    )
    echo_rows, population = old._echo(
        f"echo-invariance-v1-{split}-echo", PROTOCOL[f"{split}_echo_seed"],
        PROTOCOL[f"{split}_echo_worlds"],
    )
    if len(echo_rows) % 2 or any(
        not echo_rows[index].family.endswith("_clean")
        or not echo_rows[index + 1].family.endswith("_ghost")
        or echo_rows[index].world_id.removesuffix("clean") != echo_rows[index + 1].world_id.removesuffix("ghost")
        or not torch.equal(echo_rows[index].timestamps_ms, echo_rows[index + 1].timestamps_ms)
        for index in range(0, len(echo_rows), 2)
    ):
        raise RuntimeError("paired clean/ghost source clock is not aligned")
    info = {"broad_worlds": len(broad), "paired_echo_worlds": len(echo_rows) // 2,
            "population": population}
    return broad, echo_rows, info


@torch.no_grad()
def _cache(model: live.SceneCrossingDirectionalModel,
           examples: list[training.SceneCrossingExample], device: torch.device) -> list[Cached]:
    model.eval()
    output = []
    for index, item in enumerate(examples):
        people = item.people.unsqueeze(0).to(device)
        mask = item.people_mask.unsqueeze(0).to(device)
        camera = item.camera_meta.unsqueeze(0).to(device)
        hidden = model.exit_expert._forward_hidden(people, mask, camera)[0]
        logits = model(people, mask, camera)[0]
        feature = torch.cat((hidden, logits[:, 1, :]), dim=-1)
        output.append(Cached(item, feature.detach().cpu().clone(), logits.detach().cpu().clone()))
        if (index + 1) % 100 == 0:
            print(json.dumps({"phase": "teacher_cache", "examples": index + 1}), flush=True)
    return output


def _corrected_logits(model: CausalScoreDenoiser, rows: list[Cached],
                      device: torch.device) -> list[torch.Tensor]:
    model.eval()
    output = []
    with torch.no_grad():
        for row in rows:
            correction = model(row.feature.unsqueeze(0).to(device))[0].cpu()
            # Entry scores are copied exactly. The two exit lanes can change.
            output.append(torch.stack((row.logits[:, 0, :], row.logits[:, 1, :] + correction), dim=1))
    return output


def _score(rows: list[Cached], logits: list[torch.Tensor],
           thresholds: tuple[tuple[float, float], ...], prominence: float) -> dict[str, Any]:
    return training._evaluate_logits(
        [row.example for row in rows], logits,
        thresholds=thresholds, peak_prominence=prominence,
    )


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = metrics["by_family"].get(family, {})
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _gate(base: Mapping[str, Any], candidate: Mapping[str, Any],
          ghost_base: Mapping[str, Any], ghost_candidate: Mapping[str, Any],
          *, min_ghost_fp_gain: int) -> dict[str, Any]:
    full, cand = base["confusion"], candidate["confusion"]
    before, after = ghost_base["confusion"], ghost_candidate["confusion"]
    checks = {
        "overall_tp": int(cand["tp"]) >= int(full["tp"]),
        "overall_fp": int(cand["fp"]) <= int(full["fp"]),
        "overall_duplicates": candidate["duplicates"] <= base["duplicates"],
        "overall_wrong_direction": candidate["wrong_direction"] <= base["wrong_direction"],
        "ghost_fp_gain": int(before["fp"]) - int(after["fp"]) >= min_ghost_fp_gain,
        "ghost_tp": int(after["tp"]) >= int(before["tp"]),
        "ghost_duplicates": ghost_candidate["duplicates"] <= ghost_base["duplicates"],
        "ghost_wrong_direction": ghost_candidate["wrong_direction"] <= ghost_base["wrong_direction"],
    }
    checks.update({
        f"family_{family}": _family_error(candidate, family) <= _family_error(base, family)
        for family in PROTECTED
    })
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "tp_delta": int(cand["tp"]) - int(full["tp"]),
        "fp_delta": int(cand["fp"]) - int(full["fp"]),
        "duplicates_delta": candidate["duplicates"] - base["duplicates"],
        "ghost_fp_reduction": int(before["fp"]) - int(after["fp"]),
    }


def _key(base: Mapping[str, Any], candidate: Mapping[str, Any],
         ghost_base: Mapping[str, Any], ghost_candidate: Mapping[str, Any]) -> tuple[int, ...]:
    baseline = base["confusion"]
    changed = candidate["confusion"]
    ghost_before = ghost_base["confusion"]
    ghost_after = ghost_candidate["confusion"]
    violations = [
        max(0, changed["fp"] - baseline["fp"]),
        max(0, baseline["tp"] - changed["tp"]),
        max(0, candidate["duplicates"] - base["duplicates"]),
        max(0, candidate["wrong_direction"] - base["wrong_direction"]),
        max(0, ghost_before["tp"] - ghost_after["tp"]),
        max(0, ghost_candidate["duplicates"] - ghost_base["duplicates"]),
        *(max(0, _family_error(candidate, f) - _family_error(base, f)) for f in PROTECTED),
    ]
    return (max(violations), sum(violations), ghost_after["fp"],
            changed["fp"] + changed["fn"], -changed["tp"], candidate["duplicates"])


def _learn(adapter: CausalScoreDenoiser, broad: list[Cached], pairs: list[Cached],
           dev: list[Cached], dev_ghost: list[Cached],
           baseline: Mapping[str, Any], baseline_ghost: Mapping[str, Any],
           thresholds: tuple[tuple[float, float], ...], prominence: float,
           device: torch.device) -> tuple[int, list[dict[str, Any]], dict[str, torch.Tensor]]:
    if not pairs or not broad or len(pairs) % 2:
        raise RuntimeError("invariance training requires broad and matched echo populations")
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=PROTOCOL["learning_rate"], weight_decay=0.001)
    best = {name: tensor.detach().cpu().clone() for name, tensor in adapter.state_dict().items()}
    best_epoch, best_key = 0, _key(baseline, baseline, baseline_ghost, baseline_ghost)
    history: list[dict[str, Any]] = []
    order = list(range(len(pairs) // 2))

    def distill(scores: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | float = 1.0) -> torch.Tensor:
        return (F.binary_cross_entropy_with_logits(scores, target, reduction="none") * weight).mean()

    for epoch in range(1, PROTOCOL["epochs"] + 1):
        random.Random(PROTOCOL["model_seed"] + epoch).shuffle(order)
        adapter.train()
        loss_sum = 0.0
        for first in range(0, len(order), PROTOCOL["batch_pairs"]):
            selected = order[first:first + PROTOCOL["batch_pairs"]]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for i, pair_index in enumerate(selected):
                clean = pairs[2 * pair_index]
                ghost = pairs[2 * pair_index + 1]
                if not torch.equal(clean.example.timestamps_ms, ghost.example.timestamps_ms):
                    raise RuntimeError("clean/echo training time misaligned")
                outputs = adapter(torch.stack((clean.feature, ghost.feature)).to(device))
                clean_base = clean.logits[:, 1, :].to(device)
                ghost_base = ghost.logits[:, 1, :].to(device)
                target = torch.sigmoid(clean_base).detach()
                deviation = (torch.sigmoid(ghost_base) - target).abs().detach()
                ghost_weight = 1.0 + PROTOCOL["teacher_ghost_discrepancy_weight"] * deviation
                ghost_loss = distill(ghost_base + outputs[1], target, ghost_weight)
                clean_loss = distill(clean_base + outputs[0], target)

                ordinary = broad[(first + i + epoch) % len(broad)]
                ordinary_base = ordinary.logits[:, 1, :].to(device)
                ordinary_correction = adapter(ordinary.feature.unsqueeze(0).to(device))[0]
                ordinary_loss = distill(ordinary_base + ordinary_correction, torch.sigmoid(ordinary_base).detach())
                losses.append(
                    ghost_loss + PROTOCOL["clean_preservation_weight"] * clean_loss
                    + PROTOCOL["broad_preservation_weight"] * ordinary_loss
                )
            batch_loss = torch.stack(losses).mean()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=2.0)
            optimizer.step()
            loss_sum += float(batch_loss.detach()) * len(selected)

        corrected = _corrected_logits(adapter, dev, device)
        corrected_ghost = _corrected_logits(adapter, dev_ghost, device)
        candidate = _score(dev, corrected, thresholds, prominence)
        candidate_ghost = _score(dev_ghost, corrected_ghost, thresholds, prominence)
        key = _key(baseline, candidate, baseline_ghost, candidate_ghost)
        gate = _gate(
            baseline, candidate, baseline_ghost, candidate_ghost,
            min_ghost_fp_gain=PROTOCOL["minimum_dev_ghost_fp_reduction"],
        )
        row = {
            "epoch": epoch,
            "train_distillation_loss": loss_sum / max(1, len(order)),
            "selection_key": list(key),
            "overall": {key: base._compact(candidate)[key] for key in ("tp", "fp", "fn", "duplicates", "wrong_direction")},
            "ghost": {key: base._compact(candidate_ghost)[key] for key in ("tp", "fp", "fn", "duplicates", "wrong_direction")},
            "validation_gate_pass": gate["pass"],
        }
        history.append(row)
        print(json.dumps({"phase": "epoch", **row}), flush=True)
        if key < best_key:
            best_key = key
            best_epoch = epoch
            best = {name: value.detach().cpu().clone() for name, value in adapter.state_dict().items()}

    adapter.load_state_dict(best)
    return best_epoch, history, best


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists() or RUN_STATE.exists() or SELECTED.exists():
        raise RuntimeError("invariance experiment already started")
    if not torch.cuda.is_available():
        raise RuntimeError("invariance experiment requires laptop CUDA")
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

    with exclusive_heavy_job(ROOT, action="echo-invariance-student-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_frozen_train_and_validation"})
        broad_train, paired_train, train_info = _dataset("train")
        broad_dev, paired_dev, dev_info = _dataset("dev")
        _verify()
        model, metadata, source_digest = base._source_model()
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "freezing_teacher_tensors", "train": train_info, "validation": dev_info})
        train_broad = _cache(model, broad_train, device)
        train_pairs = _cache(model, paired_train, device)
        validation = _cache(model, [*broad_dev, *paired_dev], device)
        dev_ghost = [row for row in validation if row.example.family.endswith("_ghost")]
        baseline = _score(validation, [row.logits for row in validation], thresholds, prominence)
        baseline_ghost = _score(dev_ghost, [row.logits for row in dev_ghost], thresholds, prominence)
        dev_population_pass = all(
            dev_info["population"][pattern]["ghosts"] >= PROTOCOL["min_ghosts_per_pattern"]
            for pattern in old.ECHO_PATTERNS
        )
        result: dict[str, Any] = {
            "schema_version": 1, "kind": "passage_echo_invariance_student_v1_result",
            "date": DATE, "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": source_digest,
            "train_population": train_info, "validation_population": dev_info,
            "baseline": base._compact(baseline),
            "baseline_ghost": base._compact(baseline_ghost),
            "data_policy": "synthetic-only; no real labels or independent model selection",
            "production_action": "none_P065_retained",
        }
        if not dev_population_pass or baseline_ghost["confusion"]["fp"] < PROTOCOL["minimum_dev_ghost_baseline_fp"]:
            result.update(decision="invalid_insufficient_ghost_validation_population", independent_generated=False)
            _write(RESULT, result)
            RUN_STATE.unlink(missing_ok=True)
            return result

        adapter = CausalScoreDenoiser().to(device)
        _write(RUN_STATE, {"date": DATE, "stage": "training_causal_denoiser", "train": train_info, "validation": dev_info})
        selected_epoch, history, selected_state = _learn(
            adapter, train_broad, train_pairs, validation, dev_ghost,
            baseline, baseline_ghost, thresholds, prominence, device,
        )
        corrected = _score(validation, _corrected_logits(adapter, validation, device), thresholds, prominence)
        corrected_ghost = _score(dev_ghost, _corrected_logits(adapter, dev_ghost, device), thresholds, prominence)
        validation_gate = _gate(
            baseline, corrected, baseline_ghost, corrected_ghost,
            min_ghost_fp_gain=PROTOCOL["minimum_dev_ghost_fp_reduction"],
        )
        result.update(
            selected_epoch=selected_epoch, history=history,
            candidate=base._compact(corrected), candidate_ghost=base._compact(corrected_ghost),
            validation_gate=validation_gate,
        )
        if selected_epoch == 0 or not validation_gate["pass"]:
            result.update(
                decision="reject_echo_invariance_student_before_independent",
                independent_generated=False,
                next_action="Do not alter weights, seeds or loss on consumed validation. Reconsider temporal model inputs or stronger paired physical supervision.",
            )
            _write(RESULT, result)
            RUN_STATE.unlink(missing_ok=True)
            return result

        # Freeze the exact selected model before opening independent synthetic data.
        SELECTED.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "architecture": "causal-score-denoiser-v1", "source_p065_sha256": source_digest,
            "freeze_sha256": sha256_file(FREEZE),
            "state_dict": selected_state,
        }, SELECTED)
        selected_digest = sha256_file(SELECTED)
        _write(RUN_STATE, {
            "date": DATE, "stage": "frozen_validation_winner_before_independent",
            "selected_epoch": selected_epoch, "checkpoint_sha256": selected_digest,
        })
        independent_broad, independent_pairs, independent_info = _dataset("independent")
        independent_rows = _cache(model, [*independent_broad, *independent_pairs], device)
        independent_ghost = [row for row in independent_rows if row.example.family.endswith("_ghost")]
        independent_base = _score(
            independent_rows, [row.logits for row in independent_rows], thresholds, prominence,
        )
        independent_base_ghost = _score(
            independent_ghost, [row.logits for row in independent_ghost], thresholds, prominence,
        )
        independent_candidate = _score(
            independent_rows, _corrected_logits(adapter, independent_rows, device), thresholds, prominence,
        )
        independent_candidate_ghost = _score(
            independent_ghost, _corrected_logits(adapter, independent_ghost, device), thresholds, prominence,
        )
        independent_gate = _gate(
            independent_base, independent_candidate, independent_base_ghost, independent_candidate_ghost,
            min_ghost_fp_gain=PROTOCOL["minimum_independent_ghost_fp_reduction"],
        )
        result.update(
            decision=("supports_candidate_for_runtime_parity_and_reviewed_real" if independent_gate["pass"]
                      else "reject_echo_invariance_student_on_independent"),
            independent_generated=True,
            independent_population=independent_info,
            independent_baseline=base._compact(independent_base),
            independent_baseline_ghost=base._compact(independent_base_ghost),
            independent_candidate=base._compact(independent_candidate),
            independent_candidate_ghost=base._compact(independent_candidate_ghost),
            independent_gate=independent_gate,
            checkpoint_sha256=selected_digest,
            next_action="If independent succeeds, implement and prove batch/incremental parity before reviewed-real replay. Never deploy solely on synthetic results.",
        )
        _write(RESULT, result)
        RUN_STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
