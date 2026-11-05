"""Synthetic-only edge-relative geometry challenger for P065 tangential exits.

P065 already sees normalized box geometry and camera-local motion, but the
first person layer must infer scale-normalized edge approach from separate
center, width and velocity channels.  The reviewed low-score tangential miss
and its synthetic reconstruction both involve a subject narrowing near the
source image edge.  This challenger makes that relation explicit without
opening any P065-zeroed confidence/pose/association input.

Every P065 weight stays frozen.  A zero-initialized 8->64 projection of fixed
edge-relative features is added to the exit expert's first person layer.  The
features use only P065-active geometry/motion columns, so epoch zero is exactly
P065 and entry behavior, decoder thresholds and settlement stay unchanged.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.tangential_active_input_bottleneck import run as base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = base.SOURCE
BASE_HELPER = Path(base.__file__).resolve()
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/tangential-edge-relative-geometry-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-edge-relative-geometry-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/tangential-edge-relative-geometry-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/tangential-edge-relative-geometry-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/tangential-edge-relative-geometry-v1-20261106.pt"

DEBUG_SEED = 2026124890
PROTOCOL = {
    "train_seed": 2026124801,
    "validation_seed": 2026124802,
    "independent_dev_seed": 2026124803,
    "model_seed": 2026124804,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 2e-4,
    "source_preservation_weight": 0.25,
    "training_device": "cuda",
    "source_fps": [15.0, 20.0, 30.0],
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {"scale": .005, "multi_crossing": 32, "continuous_stream": 12, "local_multiplicity": 48, "handoff_robustness": 0, "dense_crowd": 128, "tangential_edge_transfer": 192},
    "validation": {"scale": .003, "multi_crossing": 16, "continuous_stream": 6, "local_multiplicity": 24, "handoff_robustness": 0, "dense_crowd": 64, "tangential_edge_transfer": 96},
    "independent_dev": {"scale": .003, "multi_crossing": 16, "continuous_stream": 6, "local_multiplicity": 24, "handoff_robustness": 0, "dense_crowd": 64, "tangential_edge_transfer": 96},
}
POPULATION_GATE = dict(base.POPULATION_GATE)
ACCEPTANCE = dict(base.ACCEPTANCE)
SOURCE_PATHS = base.SOURCE_PATHS

# P065 active motion layout: current dx/dlog-width, then the same pair at the
# 250/750/1250 ms horizons.  These are all inside the frozen active-input set.
EDGE_DX_INDEXES = (70, 77, 83, 89)
EDGE_DLOGW_INDEXES = (72, 79, 85, 91)
EDGE_FEATURE_DIM = 8


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_tangential_edge_relative_geometry_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _edge_features(value: torch.Tensor) -> torch.Tensor:
    """Return fixed, bounded edge-relative features from P065-active columns."""

    cx = value[..., 0]
    width = value[..., 2].clamp_min(0.02)
    side = torch.where(cx >= 0.5, torch.ones_like(cx), -torch.ones_like(cx))

    # Signed position is side-preserving; clearance is side-invariant.  Both
    # are measured in body widths so a narrow edge fragment is not treated as
    # equivalent to a large centered box with the same normalized x position.
    signed_edge_position = ((cx - 0.5) / width).clamp(-8.0, 8.0) / 4.0
    nearest_edge_clearance = ((0.5 - (cx - 0.5).abs()) / width - 0.5).clamp(-4.0, 8.0) / 4.0

    speeds = []
    pressures = []
    for dx_index, dlogw_index in zip(EDGE_DX_INDEXES, EDGE_DLOGW_INDEXES, strict=True):
        # dx is normalized by 0.5 frame-width/s in the owner.  Convert to
        # frame-width/s, then to body-widths/s and orient positive toward the
        # nearest horizontal image edge.  The clamp is only a numeric bound;
        # no thresholding or candidate-specific hand gate is introduced.
        edge_speed = (side * (0.5 * value[..., dx_index]) / width).clamp(-8.0, 8.0) / 4.0
        # dlog-width is normalized by 2 /s.  Negative means narrowing.  Pair it
        # with edge approach so the model gets the reviewed "move toward edge
        # while narrowing" relation directly instead of learning a product.
        narrowing = (-value[..., dlogw_index]).clamp(-2.0, 2.0)
        speeds.append(edge_speed)
        pressures.append((edge_speed + narrowing).clamp(-2.0, 2.0))

    # Keep only two pressure horizons to avoid duplicating the full motion
    # history that repeatedly regressed broad recall in prior experiments.
    return torch.stack((
        signed_edge_position,
        nearest_edge_clearance,
        speeds[0],
        speeds[1],
        speeds[2],
        speeds[3],
        pressures[0],
        pressures[2],
    ), dim=-1)


class FrozenLinearWithEdgeRelativeGeometry(nn.Module):
    def __init__(self, source: nn.Linear) -> None:
        super().__init__()
        self.source = deepcopy(source)
        self.source.requires_grad_(False)
        self.edge = nn.Linear(EDGE_FEATURE_DIM, source.out_features, bias=False)
        nn.init.zeros_(self.edge.weight)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.source(value) + self.edge(_edge_features(value))


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    active = set(base._active_input_indexes(source))
    required = {0, 2, *EDGE_DX_INDEXES, *EDGE_DLOGW_INDEXES}
    if not required.issubset(active):
        raise RuntimeError(f"edge-relative feature contract changed: missing={sorted(required-active)}")
    model = deepcopy(source)
    model.exit_expert.person[0] = FrozenLinearWithEdgeRelativeGeometry(source.exit_expert.person[0])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.exit_expert.person[0].edge.weight.requires_grad_(True)
    return model


def _trainable_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_examples(split: str, seed: int, config: Mapping[str, Any]):
    if list(base.PROTOCOL["source_fps"]) != list(PROTOCOL["source_fps"]):
        raise RuntimeError("base/source FPS contract changed")
    return base._build_examples(split, seed, config)


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("edge-relative geometry smoke requires CUDA")
    device = torch.device("cuda")
    source, metadata, _ = base._source_model()
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.randn(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator).to(device)
    # Give geometry physically valid positive widths so the ratio probe is
    # representative and finite while the remaining active columns stay broad.
    people[..., 0] = torch.rand(people[..., 0].shape, generator=generator).to(device)
    people[..., 2] = (torch.rand(people[..., 2].shape, generator=generator).to(device) * .35 + .02)
    mask = (torch.rand(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator) > .35).to(device)
    camera = torch.randn(2, 40, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator).to(device)

    source = source.to(device).eval()
    baseline = source(people, mask, camera)
    initial = model(people, mask, camera)
    epoch0_error = float((baseline - initial).abs().max().item())

    model.exit_expert.person[0].edge.weight.normal_(0, .02)
    active = model(people, mask, camera)
    active_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
    entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())

    active_indexes = set(base._active_input_indexes(base._source_model()[0]))
    zeroed = tuple(index for index in range(live.PERSON_DIM) if index not in active_indexes)
    altered = people.clone()
    altered[..., list(zeroed)] = torch.randn(altered[..., list(zeroed)].shape, generator=generator).to(device) * 20
    zeroed_error = float((active[..., 1, :] - model(altered, mask, camera)[..., 1, :]).abs().max().item())

    future = people.clone()
    future[:, 20:] = torch.randn(future[:, 20:].shape, generator=generator).to(device) * 20
    # Restore positive widths after the broad future perturbation.
    future[:, 20:, ..., 2] = future[:, 20:, ..., 2].abs().clamp_min(.02)
    future_error = float((active[:, :20] - model(future, mask, camera)[:, :20]).abs().max().item())

    perm_people = people.clone(); perm_mask = mask.clone(); pg = torch.Generator().manual_seed(DEBUG_SEED + 2)
    for bi in range(people.shape[0]):
        for ti in range(people.shape[1]):
            for ci in range(len(live.CAMERA_ROLES)):
                order = torch.randperm(live.MAX_PEOPLE, generator=pg).to(device)
                perm_people[bi, ti, ci] = people[bi, ti, ci, order]
                perm_mask[bi, ti, ci] = mask[bi, ti, ci, order]
    permutation_error = float((active - model(perm_people, perm_mask, camera)).abs().max().item())

    features = _edge_features(people)
    finite_features = bool(torch.isfinite(features).all().item())
    first = _candidate_model(base._source_model()[0], DEBUG_SEED)
    torch.randn(1000)
    second = _candidate_model(base._source_model()[0], DEBUG_SEED)
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    trainable = [name for name, parameter in first.named_parameters() if parameter.requires_grad]
    expected = ["exit_expert.person.0.edge.weight"]
    if (
        epoch0_error > 1e-6 or active_delta <= 1e-5 or entry_error > 1e-6
        or zeroed_error > 1e-6 or future_error > 1e-6 or permutation_error > 4e-6
        or not finite_features or not deterministic or trainable != expected
    ):
        raise RuntimeError(
            "edge-relative geometry smoke failed "
            f"epoch0={epoch0_error} active={active_delta} entry={entry_error} "
            f"zeroed={zeroed_error} future={future_error} permutation={permutation_error} "
            f"finite={finite_features} deterministic={deterministic} trainable={trainable}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "active_exit_max_abs_delta": active_delta,
        "entry_max_abs_error_vs_P065": entry_error,
        "zeroed_input_perturbation_max_abs_error": zeroed_error,
        "future_causality_max_abs_error": future_error,
        "person_permutation_max_abs_error": permutation_error,
        "derived_features_finite": finite_features,
        "derived_feature_definition": [
            "signed_horizontal_edge_position_in_body_widths",
            "nearest_horizontal_edge_clearance_in_body_widths",
            "current_edge_toward_speed_in_body_widths_per_second",
            "250ms_edge_toward_speed_in_body_widths_per_second",
            "750ms_edge_toward_speed_in_body_widths_per_second",
            "1250ms_edge_toward_speed_in_body_widths_per_second",
            "current_edge_toward_plus_narrowing_pressure",
            "750ms_edge_toward_plus_narrowing_pressure",
        ],
        "raw_input_indexes": sorted({0, 2, *EDGE_DX_INDEXES, *EDGE_DLOGW_INDEXES}),
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "trainable_parameter_names": trainable,
        "trainable_parameters": sum(parameter.numel() for parameter in first.parameters() if parameter.requires_grad),
        "thresholds": metadata["thresholds"],
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("edge-relative geometry artifacts already exist")
    source, metadata, digest = base._source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_tangential_edge_relative_geometry_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": "Can explicit scale-normalized edge approach and narrowing derived only from P065-active geometry/motion recover low-score tangential exits without broad precision or recall drift?",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "synthetic_acceptance": ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "architecture": "All P065 weights frozen. Add one zero-initialized 8->64 exit-person residual from fixed scale-normalized horizontal edge position/clearance and edge-oriented velocity/narrowing features derived only from P065-active columns.",
        "representation_rationale": "The reviewed low-score tangential exit reconstruction narrows near the source image edge. Prior active-input group ablation preserved its small target gain in geometry, while fresh generic bottleneck and six-channel rescale challengers failed. This candidate changes the representation, not the decoder, by exposing the nonlinear edge-distance/box-scale relation directly.",
        "zeroed_input_contract": "Confidence, pose and association columns 6..67 stay excluded; derived features use only already-active P065 geometry/motion columns.",
        "selective_preservation": "Only observable P065-missed tangential exit heatmap windows are free. Tangential turnbacks may suppress but not increase P065 evidence. Broad families are preservation-only.",
        "selection_contract": "Epoch zero eligible. Same strict settled-runtime key as the frozen tangential residual protocol: turnback FP, target duplicates/FN/FP, then overall FP/FN, wrong-direction, duplicates and F1.",
        "decoder_contract": "Exact P065 thresholds and prominence; no calibration.",
        "technical_smoke": _technical_smoke(),
        "owner_sources": _source_hashes(),
        "base_helper": {"path": str(BASE_HELPER.relative_to(ROOT)), "sha256": sha256_file(BASE_HELPER)},
        "diagnostic_correction": "Invalidated close-pool isolation recovery results are not used. The corrected V5 census did not authorize a pooling challenger.",
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze():
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if (
        frozen.get("helper_sha256") != sha256_file(Path(__file__))
        or frozen.get("owner_sources") != _source_hashes()
        or frozen.get("base_helper", {}).get("sha256") != sha256_file(BASE_HELPER)
        or frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE)
    ):
        raise RuntimeError("edge-relative geometry freeze binding changed")
    return frozen


def run():
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("edge-relative geometry fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("edge-relative geometry requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="tangential-edge-relative-geometry-v1"):
        _write_state("building_train")
        train = _build_examples("tangential-edge-relative-geometry-v1-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        _write_state("building_validation", train_worlds=len(train))
        validation = _build_examples("tangential-edge-relative-geometry-v1-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"])
        source, metadata, digest = base._source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_patterns = base._pattern_map("tangential-edge-relative-geometry-v1-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        val_patterns = base._pattern_map("tangential-edge-relative-geometry-v1-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"])
        train_fit, stats = base._selective_training_examples(source, train, train_patterns, thresholds=thresholds, prominence=prominence, device=device)
        if int(stats["free_observable_exit_misses"]) < int(POPULATION_GATE["train_free_observable_exit_misses_min"]):
            raise RuntimeError(f"edge-relative geometry population gate failed: {stats}")
        model = _candidate_model(base._source_model()[0], PROTOCOL["model_seed"])
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        _write_state("training", train_worlds=len(train), validation_worlds=len(validation), adaptation_stats=stats, trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
        model, selected_epoch, selected_loss, history = training.train_model(
            train_fit, validation,
            model_seed=PROTOCOL["model_seed"], epochs=PROTOCOL["epochs"], batch_size=PROTOCOL["batch_size"],
            learning_rate=PROTOCOL["learning_rate"], device=device, initial_model=model,
            source_preservation_weight=PROTOCOL["source_preservation_weight"],
            selection_key_fn=lambda candidate: base._selection_key(candidate, validation, val_patterns, thresholds=thresholds, prominence=prominence, device=device),
        )
        selected_key = list(base._selection_key(model, validation, val_patterns, thresholds=thresholds, prominence=prominence, device=device))
        state = {"edge.weight": model.exit_expert.person[0].edge.weight.detach().cpu().clone()}
        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "tangential_edge_relative_geometry_v1_selected_state", "source_p065_sha256": digest,
            "protocol": PROTOCOL, "selected_epoch": int(selected_epoch), "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key, "state_dict": state, "helper_sha256": sha256_file(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)
        _write_state("building_independent_dev", selected_epoch=int(selected_epoch), selected_state_sha256=selected_sha, selected_validation_runtime_key=selected_key)
        independent = _build_examples("tangential-edge-relative-geometry-v1-independent-dev", PROTOCOL["independent_dev_seed"], PROTOCOL["independent_dev"])
        dev_patterns = base._pattern_map("tangential-edge-relative-geometry-v1-independent-dev", PROTOCOL["independent_dev_seed"], PROTOCOL["independent_dev"])
        baseline = base._eval_bundle(base._source_model()[0].to(device), independent, dev_patterns, thresholds=thresholds, prominence=prominence, device=device)
        candidate = base._eval_bundle(model, independent, dev_patterns, thresholds=thresholds, prominence=prominence, device=device)
        acceptance = base._accept(baseline, candidate)
        if acceptance["pass"]:
            torch.save({
                "kind": "tangential_edge_relative_geometry_v1_branch", "source_p065_sha256": digest,
                "protocol": PROTOCOL, "selected_epoch": int(selected_epoch), "selected_state_sha256": selected_sha, "state_dict": state,
            }, BRANCH)
        result = {
            "schema_version": 1, "kind": "passage_tangential_edge_relative_geometry_v1_result", "date": "2026-11-06",
            "decision": "integrate_runtime_and_freeze_before_reviewed_real" if acceptance["pass"] else "reject_before_reviewed_real",
            "selected_epoch": int(selected_epoch), "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key, "history": history, "adaptation_stats": stats,
            "independent_dev_baseline": baseline, "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance, "technical_smoke": frozen["technical_smoke"],
            "trainable_parameter_names": trainable, "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "selected_state": {"path": str(SELECTED_STATE.relative_to(ROOT)), "sha256": selected_sha},
            "branch": None if not acceptance["pass"] else {"path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)},
            "reviewed_real_used": False, "production_action": "none_P065_retained",
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        _write_json(RESULT, result)
        _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
        return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--freeze", action="store_true"); parser.add_argument("--smoke", action="store_true"); args = parser.parse_args()
    if args.smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True)); return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True)); return
    result = run()
    print(json.dumps({"decision": result["decision"], "selected_epoch": result["selected_epoch"], "synthetic_acceptance": result["synthetic_acceptance"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
