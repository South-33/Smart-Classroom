"""Synthetic-only anonymous-slot temporal trace smoke for Passage.

The installed P065 directional model stays frozen.  A zero-initialized exit-only
residual temporalizes P065's existing permutation-invariant camera-local set
slots before combining cameras.  No tracker ID, actor identity, cross-camera
identity or lifecycle label is an input.  This is an architecture-development
probe only; it has no production forward_step implementation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "pipeline/passage/output/tmp"
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
EXCLUDED_EXIT_COLUMNS = tuple(range(6, 68))

SMOKE = {
    "train_seed": 2026111111,
    "dev_seed": 2026111112,
    "train_scale": 0.02,
    "dev_scale": 0.01,
    "train_multi_crossing": 96,
    "dev_multi_crossing": 36,
    "train_continuous_stream": 24,
    "dev_continuous_stream": 12,
    "train_local_multiplicity": 96,
    "dev_local_multiplicity": 48,
    "train_handoff_robustness": 16,
    "dev_handoff_robustness": 8,
    "train_dense_crowd": 96,
    "dev_dense_crowd": 48,
    "train_tangential_edge_transfer": 48,
    "dev_tangential_edge_transfer": 24,
    "source_fps": (15.0, 20.0, 30.0),
    "epochs": 8,
    "batch_size": 12,
    "learning_rate": 0.0003,
    "source_preservation_weight": 4.0,
    "slot_temporal_dilations": (1, 2, 4, 8),
    "hidden_dim": 64,
}


class AnonymousSlotTemporalResidual(nn.Module):
    """Keep camera-local anonymous set slots separate through a causal TCN."""

    def __init__(self, source: live.SceneCrossingDirectionalModel) -> None:
        super().__init__()
        self.base = deepcopy(source).eval()
        self.base.requires_grad_(False)
        dim = live.PERSON_EMBED_DIM
        self.slot_temporal = nn.ModuleList(
            live.CausalConvBlock(dim, int(dilation))
            for dilation in SMOKE["slot_temporal_dilations"]
        )
        flat_dim = len(live.CAMERA_ROLES) * live.PERSON_SET_SLOTS * dim
        meta_dim = len(live.CAMERA_ROLES) * live.CAMERA_META_DIM
        self.readout = nn.Sequential(
            nn.Linear(flat_dim + meta_dim, int(SMOKE["hidden_dim"])),
            nn.ReLU(),
            nn.Linear(int(SMOKE["hidden_dim"]), len(live.EVENT_LANES)),
        )
        # Epoch zero is exactly P065.  The probe must earn every changed logit.
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, people, people_mask, camera_meta, lifecycle_events=None):
        del lifecycle_events
        base_logits = self.base(people, people_mask, camera_meta)
        exit_expert = self.base.exit_expert
        encoded = exit_expert.person(people)
        slots = exit_expert.person_set(encoded, people_mask)
        # B,T,C,S,D -> (B*C*S),D,T.  The same causal operator is shared by
        # every anonymous query slot and camera; camera/slot identities never
        # enter as numeric features.
        batch, steps, cameras, slots_count, dim = slots.shape
        trace = (
            slots.permute(0, 2, 3, 4, 1)
            .reshape(batch * cameras * slots_count, dim, steps)
        )
        for block in self.slot_temporal:
            trace = block(trace)
        trace = (
            trace.reshape(batch, cameras, slots_count, dim, steps)
            .permute(0, 4, 1, 2, 3)
            .reshape(batch, steps, cameras * slots_count * dim)
        )
        residual = self.readout(
            torch.cat((trace, camera_meta.flatten(start_dim=-2)), dim=-1)
        )
        logits = base_logits.clone()
        logits[..., 1, :] = logits[..., 1, :] + residual
        return logits


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    confusion = metrics["confusion"]
    return {
        "tp": int(confusion["tp"]),
        "fp": int(confusion["fp"]),
        "fn": int(confusion["fn"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "f1": float(metrics["f1"]),
        "by_family": metrics.get("by_family", {}),
    }


def _family_error(row: dict[str, Any], family: str) -> int:
    item = (row.get("by_family") or {}).get(family) or {}
    return int(item.get("fp", 0)) + int(item.get("fn", 0))


def _acceptance(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    base_local = (baseline.get("by_family") or {}).get("local_multiplicity", {})
    cand_local = (candidate.get("by_family") or {}).get("local_multiplicity", {})
    checks = {
        "aggregate_fp_nonincrease": candidate["fp"] <= baseline["fp"],
        "duplicates_nonincrease": candidate["duplicates"] <= baseline["duplicates"],
        "wrong_direction_nonincrease": candidate["wrong_direction"] <= baseline["wrong_direction"],
        "local_multiplicity_tp_strict_gain": int(cand_local.get("tp", 0)) > int(base_local.get("tp", 0)),
        "local_multiplicity_error_strict_decrease": _family_error(candidate, "local_multiplicity") < _family_error(baseline, "local_multiplicity"),
        "multi_crossing_error_nonincrease": _family_error(candidate, "multi_crossing") <= _family_error(baseline, "multi_crossing"),
        "dense_crowd_error_nonincrease": _family_error(candidate, "dense_crowd") <= _family_error(baseline, "dense_crowd"),
        "continuous_stream_error_nonincrease": _family_error(candidate, "continuous_stream") <= _family_error(baseline, "continuous_stream"),
        "tangential_error_nonincrease": _family_error(candidate, "tangential_edge_transfer") <= _family_error(baseline, "tangential_edge_transfer"),
    }
    return {"checks": checks, "pass": all(checks.values())}


def _build(split: str) -> list[training.SceneCrossingExample]:
    prefix = "train" if split == "scene-crossing-train" else "dev"
    return training.build_examples(
        split=split,
        scale=float(SMOKE[f"{prefix}_scale"]),
        seed=int(SMOKE[f"{prefix}_seed"]),
        multi_crossing=int(SMOKE[f"{prefix}_multi_crossing"]),
        continuous_stream=int(SMOKE[f"{prefix}_continuous_stream"]),
        local_multiplicity=int(SMOKE[f"{prefix}_local_multiplicity"]),
        handoff_robustness=int(SMOKE[f"{prefix}_handoff_robustness"]),
        dense_crowd=int(SMOKE[f"{prefix}_dense_crowd"]),
        tangential_edge_transfer=int(SMOKE[f"{prefix}_tangential_edge_transfer"]),
        source_fps_values=SMOKE["source_fps"],
        dataset_workers=1,
    )


def _contract_probe(model: AnonymousSlotTemporalResidual, *, seed: int) -> dict[str, Any]:
    model = deepcopy(model).cpu().eval()
    generator = torch.Generator().manual_seed(seed)
    people = torch.randn(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator)
    mask = torch.rand(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator) > 0.30
    meta = torch.rand(2, 40, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator)
    with torch.inference_mode():
        expected = model(people, mask, meta)
        changed = people.clone()
        changed[..., EXCLUDED_EXIT_COLUMNS] = torch.randn(
            changed[..., EXCLUDED_EXIT_COLUMNS].shape, generator=generator
        ) * 20.0
        changed_logits = model(changed, mask, meta)
        permutation = torch.randperm(live.MAX_PEOPLE, generator=generator)
        permuted = model(people[..., permutation, :], mask[..., permutation], meta)
    return {
        "entry_exact_source_shape": list(expected[..., 0, :].shape),
        "exit_excluded_field_max_abs_error": float((expected[..., 1, :] - changed_logits[..., 1, :]).abs().max()),
        "person_permutation_max_abs_error": float((expected - permuted).abs().max()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="smoke")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    configure_development_environment()
    lower_current_process_priority()
    torch.set_num_threads(1)

    source_model, source_meta, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(source_model, live.SceneCrossingDirectionalModel):
        raise AssertionError("P065 directional source required")
    probe = AnonymousSlotTemporalResidual(source_model)
    with torch.inference_mode():
        g = torch.Generator().manual_seed(2026111110)
        people = torch.randn(1, 24, 2, live.MAX_PEOPLE, live.PERSON_DIM, generator=g)
        mask = torch.rand(1, 24, 2, live.MAX_PEOPLE, generator=g) > 0.25
        meta = torch.rand(1, 24, 2, live.CAMERA_META_DIM, generator=g)
        source_logits = source_model(people, mask, meta)
        probe_logits = probe(people, mask, meta)
        epoch0_error = float((source_logits - probe_logits).abs().max())
    if epoch0_error != 0.0:
        raise AssertionError(f"zero residual must match P065 exactly, got {epoch0_error}")
    initial_contract = _contract_probe(probe, seed=2026111113)
    if initial_contract["exit_excluded_field_max_abs_error"] != 0.0:
        raise AssertionError("excluded P065 exit inputs affect anonymous-slot branch")
    if initial_contract["person_permutation_max_abs_error"] > 1e-5:
        raise AssertionError("anonymous-slot model is not person-permutation invariant")
    if args.prepare_only:
        print(json.dumps({"source_sha256": source_sha, "protocol": SMOKE, "epoch0_error": epoch0_error, "contract": initial_contract}, indent=2, sort_keys=True))
        return

    checkpoint = OUT / f"anonymous-slot-temporal-{args.tag}.pt"
    result_path = OUT / f"anonymous-slot-temporal-{args.tag}-result.json"
    for path in (checkpoint, result_path):
        if path.exists():
            raise RuntimeError(f"refusing to overwrite experiment artifact: {path}")

    started = time.perf_counter()
    with exclusive_heavy_job(ROOT, action="anonymous-slot-temporal-smoke"):
        train_examples = _build("scene-crossing-train")
        dev_examples = _build("scene-crossing-dev")
        candidate, best_epoch, best_dev_loss, history = training.train_model(
            train_examples,
            dev_examples,
            model_seed=int(SMOKE["train_seed"]),
            epochs=int(SMOKE["epochs"]),
            batch_size=int(SMOKE["batch_size"]),
            learning_rate=float(SMOKE["learning_rate"]),
            device=torch.device("cuda"),
            initial_model=probe,
            source_preservation_weight=float(SMOKE["source_preservation_weight"]),
        )
        thresholds = tuple(tuple(float(v) for v in row) for row in source_meta["thresholds"])
        peak_prominence = float(source_meta["peak_prominence"])
        baseline_metrics = training.evaluate(
            source_model.to("cuda"), dev_examples,
            thresholds=thresholds, peak_prominence=peak_prominence, device=torch.device("cuda"),
        )
        candidate_metrics = training.evaluate(
            candidate.to("cuda"), dev_examples,
            thresholds=thresholds, peak_prominence=peak_prominence, device=torch.device("cuda"),
        )

    candidate = candidate.cpu().eval()
    contract = _contract_probe(candidate, seed=2026111114)
    if contract["exit_excluded_field_max_abs_error"] != 0.0:
        raise AssertionError("trained candidate violates excluded-field invariance")
    if contract["person_permutation_max_abs_error"] > 1e-5:
        raise AssertionError("trained candidate violates person-permutation invariance")
    baseline = _summary(baseline_metrics)
    selected = _summary(candidate_metrics)
    acceptance = _acceptance(baseline, selected)
    payload = {
        "kind": "anonymous_slot_temporal_residual_smoke",
        "synthetic_only": True,
        "source_sha256": source_sha,
        "protocol": SMOKE,
        "selected_epoch": best_epoch,
        "selected_dev_loss": best_dev_loss,
        "epoch_history": history,
        "state_dict": candidate.state_dict(),
    }
    torch.save(payload, checkpoint)
    result = {
        "schema_version": 1,
        "kind": "passage_anonymous_slot_temporal_smoke",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "rendered_diagnostic_used_for_selection": False,
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "source_sha256": source_sha,
        "protocol": SMOKE,
        "epoch0_max_abs_error_vs_p065": epoch0_error,
        "selected_epoch": best_epoch,
        "selected_dev_loss": best_dev_loss,
        "train_worlds": len(train_examples),
        "dev_worlds": len(dev_examples),
        "baseline_dev": baseline,
        "candidate_dev": selected,
        "contract": contract,
        "acceptance": acceptance,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(checkpoint),
        "helper_sha256": sha256_file(Path(__file__)),
        "seconds": time.perf_counter() - started,
        "decision": "eligible_for_runtime_integration_probe" if acceptance["pass"] else "reject_before_runtime_integration",
    }
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(result_path), "decision": result["decision"], "baseline": baseline, "candidate": selected, "acceptance": acceptance}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
