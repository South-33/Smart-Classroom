"""Synthetic-only smoke for anonymous camera-local temporal trace preservation.

P065 already owns four permutation-invariant learned set slots per camera at each
frame, but collapses those slots into one scene vector before temporal modeling.
This probe freezes P065 and temporally processes those existing anonymous slots
before adding a zero-initialized residual to the frozen exit frame vector.  It
never exposes numeric tracker IDs, actor IDs, Recognition identity, persistent
identity, or cross-camera identity to the model.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
import time
from typing import Any

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn

from pipeline.passage.scene_crossing import (
    CAMERA_ROLES,
    DIRECTIONS,
    EVENT_LANES,
    JOINT_DIM,
    PERSON_EMBED_DIM,
    PERSON_SET_SLOTS,
    CausalConvBlock,
    SceneCrossingDirectionalModel,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
MODEL = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/trace-slot-temporal-smoke-freeze-20261104.json"
REPORT = ROOT / "pipeline/passage/benchmark/receipts/trace-slot-temporal-smoke-result-20261104.json"
OUT = ROOT / "pipeline/passage/output/tmp/trace-slot-temporal-smoke-20261104"
BRANCH = OUT / "trace-slot-temporal-selected.pt"

TRAIN_SEED = 2026111211
DEV_SEED = 2026111212
MODEL_SEED = 2026111213
TRACE_DILATIONS = (1, 2, 4, 8)
EPOCHS = 10
BATCH_SIZE = 12
LEARNING_RATE = 3e-4
PRESERVATION_WEIGHT = 1.0
TRAIN_COUNTS = dict(
    multi_crossing=96,
    continuous_stream=32,
    local_multiplicity=192,
    handoff_robustness=16,
    dense_crowd=128,
    tangential_edge_transfer=48,
)
DEV_COUNTS = dict(
    multi_crossing=48,
    continuous_stream=16,
    local_multiplicity=96,
    handoff_robustness=8,
    dense_crowd=64,
    tangential_edge_transfer=24,
)


class TraceSlotResidual(nn.Module):
    """Zero-residual exit branch over frozen anonymous camera-local set slots."""

    def __init__(self, base: SceneCrossingDirectionalModel) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.base.eval()
        self.trace_temporal = nn.ModuleList(
            CausalConvBlock(PERSON_EMBED_DIM, dilation)
            for dilation in TRACE_DILATIONS
        )
        trace_dim = len(CAMERA_ROLES) * PERSON_SET_SLOTS * PERSON_EMBED_DIM
        self.trace_project = nn.Linear(trace_dim, JOINT_DIM)
        nn.init.zeros_(self.trace_project.weight)
        nn.init.zeros_(self.trace_project.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def _entry_logits(self, people, people_mask, camera_meta):
        with torch.no_grad():
            hidden = self.base._forward_hidden(people, people_mask, camera_meta)
            logits = self.base.head(hidden).reshape(
                *hidden.shape[:-1], len(DIRECTIONS), len(EVENT_LANES)
            )
        return logits[..., 0, :]

    def _exit_logits(self, people, people_mask, camera_meta):
        expert = self.base.exit_expert
        with torch.no_grad():
            encoded = expert.person(people)
            frame = expert._pool_frame(encoded, people_mask, camera_meta)
            set_slots = expert.person_set(encoded, people_mask)
        batch, steps, cameras, slots, dim = set_slots.shape
        trace = set_slots.permute(0, 2, 3, 4, 1).reshape(
            batch * cameras * slots, dim, steps
        )
        for block in self.trace_temporal:
            trace = block(trace)
        trace = trace.reshape(batch, cameras, slots, dim, steps)
        trace = trace.permute(0, 4, 1, 2, 3).reshape(batch, steps, -1)
        frame = frame + self.trace_project(trace)
        hidden = frame.transpose(1, 2)
        for block in expert.temporal:
            hidden = block(hidden)
        hidden = hidden.transpose(1, 2)
        logits = expert.head(hidden).reshape(
            *hidden.shape[:-1], len(DIRECTIONS), len(EVENT_LANES)
        )
        return logits[..., 1, :]

    def forward(self, people, people_mask, camera_meta, lifecycle_events=None):
        del lifecycle_events
        return torch.stack(
            (
                self._entry_logits(people, people_mask, camera_meta),
                self._exit_logits(people, people_mask, camera_meta),
            ),
            dim=-2,
        )


def _build(split: str, seed: int, counts: dict[str, int]):
    return training.build_examples(
        split=split,
        scale=0.01,
        seed=seed,
        dataset_workers=1,
        source_fps_values=(15.0, 20.0, 30.0),
        **counts,
    )


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    confusion = metrics["confusion"]
    return {
        "tp": int(confusion["tp"]),
        "fp": int(confusion["fp"]),
        "fn": int(confusion["fn"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "f1": float(metrics["f1"]),
        "by_family": {
            family: {
                "tp": int(row.get("tp", 0)),
                "fp": int(row.get("fp", 0)),
                "fn": int(row.get("fn", 0)),
            }
            for family, row in metrics.get("by_family", {}).items()
        },
    }


def _family_error(metrics: dict[str, Any], family: str) -> int:
    row = metrics.get("by_family", {}).get(family, {})
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _accept(baseline: dict[str, Any], candidate: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if candidate["tp"] < baseline["tp"] or candidate["fn"] > baseline["fn"]:
        reasons.append(
            f"overall recall regressed {baseline['tp']}/{baseline['fn']} -> "
            f"{candidate['tp']}/{candidate['fn']}"
        )
    for key in ("fp", "duplicates", "wrong_direction"):
        if candidate[key] > baseline[key]:
            reasons.append(f"{key} regressed {baseline[key]} -> {candidate[key]}")
    guarded = (
        "dense_crowd",
        "continuous_stream",
        "multi_crossing",
        "local_multiplicity",
        "tangential_edge_transfer",
        "handoff_robustness",
    )
    for family in guarded:
        before = _family_error(baseline, family)
        after = _family_error(candidate, family)
        if after > before:
            reasons.append(f"{family} fp+fn regressed {before} -> {after}")
    before_local = _family_error(baseline, "local_multiplicity")
    after_local = _family_error(candidate, "local_multiplicity")
    if after_local >= before_local:
        reasons.append(
            f"local_multiplicity did not strictly improve {before_local} -> {after_local}"
        )
    return not reasons, reasons


def _verify_epoch_zero(
    base: SceneCrossingDirectionalModel,
    candidate: TraceSlotResidual,
) -> float:
    generator = torch.Generator().manual_seed(MODEL_SEED + 1)
    people = torch.randn(1, 80, len(CAMERA_ROLES), 8, 93, generator=generator)
    mask = torch.rand(1, 80, len(CAMERA_ROLES), 8, generator=generator) > 0.3
    meta = torch.randn(1, 80, len(CAMERA_ROLES), 4, generator=generator)
    with torch.inference_mode():
        expected = base(people, mask, meta)
        actual = candidate(people, mask, meta)
    return float((expected - actual).abs().max())


def main() -> None:
    lower_current_process_priority()
    if REPORT.exists() or BRANCH.exists():
        raise FileExistsError("trace-slot smoke artifact already exists")
    if not FREEZE.is_file():
        raise FileNotFoundError(f"frozen protocol missing: {FREEZE}")

    owners = source_bindings(scored_runtime_only=True)
    helper_sha = sha256_file(Path(__file__))
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze.get("helper_sha256") != helper_sha:
        raise RuntimeError("trace-slot helper changed after protocol freeze")
    if freeze.get("seeds") != {
        "train": TRAIN_SEED,
        "dev": DEV_SEED,
        "model": MODEL_SEED,
    }:
        raise RuntimeError("trace-slot seeds changed after protocol freeze")
    if freeze.get("counts") != {"train": TRAIN_COUNTS, "dev": DEV_COUNTS}:
        raise RuntimeError("trace-slot counts changed after protocol freeze")

    base, metadata, model_sha = load_scene_crossing_checkpoint(MODEL)
    if not isinstance(base, SceneCrossingDirectionalModel):
        raise TypeError("P065 directional model required")
    thresholds, prominence = training._decoder_settings_from_checkpoint(MODEL)

    started = time.perf_counter()
    with exclusive_heavy_job(ROOT, action="trace-slot-temporal-smoke"):
        train = _build("trace-slot-temporal-smoke-train", TRAIN_SEED, TRAIN_COUNTS)
        dev = _build("trace-slot-temporal-smoke-dev", DEV_SEED, DEV_COUNTS)
        if owners != source_bindings(scored_runtime_only=True):
            raise RuntimeError("Passage scored sources changed during dataset build")

        torch.manual_seed(MODEL_SEED)
        random.seed(MODEL_SEED)
        torch.cuda.manual_seed_all(MODEL_SEED)
        candidate = TraceSlotResidual(deepcopy(base).eval())
        candidate.base.requires_grad_(False)
        parity_error = _verify_epoch_zero(base, candidate)
        if parity_error != 0.0:
            raise AssertionError(f"zero residual changed P065: {parity_error}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("trace-slot smoke requires CUDA")
        baseline_metrics = training.evaluate(
            base.to(device).eval(),
            dev,
            thresholds=thresholds,
            peak_prominence=prominence,
            device=device,
        )
        candidate, selected_epoch, selected_dev_loss, epochs = training.train_model(
            train,
            dev,
            model_seed=MODEL_SEED,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            device=device,
            initial_model=candidate,
            source_preservation_weight=PRESERVATION_WEIGHT,
        )
        candidate_metrics = training.evaluate(
            candidate,
            dev,
            thresholds=thresholds,
            peak_prominence=prominence,
            device=device,
        )
        baseline_compact = _compact(baseline_metrics)
        candidate_compact = _compact(candidate_metrics)
        accepted, reasons = _accept(baseline_compact, candidate_compact)

        OUT.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "kind": "passage_trace_slot_temporal_experiment_branch",
                "source_model_sha256": model_sha,
                "selected_epoch": int(selected_epoch),
                "trace_temporal": candidate.trace_temporal.state_dict(),
                "trace_project": candidate.trace_project.state_dict(),
                "synthetic_only": True,
            },
            BRANCH,
        )

    if owners != source_bindings(scored_runtime_only=True):
        raise RuntimeError("Passage scored sources changed during smoke")
    result = {
        "schema_version": 1,
        "kind": "passage_trace_slot_temporal_smoke_result",
        "date": "2026-11-04",
        "decision": "pass_smoke_only" if accepted else "reject_before_holdout",
        "production_action": "none_P065_retained",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "freeze": {
            "path": str(FREEZE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(FREEZE),
        },
        "helper_sha256": helper_sha,
        "source_model_sha256": model_sha,
        "branch_checkpoint": str(BRANCH.relative_to(ROOT)).replace("\\", "/"),
        "branch_checkpoint_sha256": sha256_file(BRANCH),
        "selected_epoch": int(selected_epoch),
        "selected_dev_loss": float(selected_dev_loss),
        "epoch_zero_max_abs_error": parity_error,
        "train_summary": training._summary(train),
        "dev_summary": training._summary(dev),
        "baseline": baseline_compact,
        "candidate": candidate_compact,
        "acceptance_passed": accepted,
        "rejection_reasons": reasons,
        "epochs": epochs,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in candidate.parameters()
            if parameter.requires_grad
        ),
        "seconds": time.perf_counter() - started,
        "policy": "No decoder calibration, no holdout, no reviewed-real replay, no identity feature. Rejection stops this branch without rescue tuning.",
    }
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": result["decision"],
        "selected_epoch": selected_epoch,
        "baseline": baseline_compact,
        "candidate": candidate_compact,
        "reasons": reasons,
        "report": str(REPORT),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
