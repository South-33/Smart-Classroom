"""Fresh synthetic P065 geometry-channel rescale challenger.

This follow-up is intentionally narrower than the rejected active-input residual.
It freezes P065 and learns only six multiplicative scales on the geometry inputs
that P065 already uses in the exit expert.  The scales act through P065's frozen
first-layer weight columns, so the challenger cannot introduce a new hidden
feature direction.  Motion/presence, zeroed pose/confidence/association inputs,
entry, decoder thresholds and settlement remain unchanged.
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
from torch.nn import functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.tangential_active_input_residual import run as base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file

ROOT = Path(__file__).resolve().parents[4]
SOURCE = base.SOURCE
BASE_HELPER = Path(base.__file__).resolve()
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/tangential-geometry-rescale-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-geometry-rescale-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/tangential-geometry-rescale-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/tangential-geometry-rescale-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/tangential-geometry-rescale-v1-20261106.pt"

DEBUG_SEED = 2026124790
PROTOCOL = {
    "train_seed": 2026124701,
    "validation_seed": 2026124702,
    "independent_dev_seed": 2026124703,
    "model_seed": 2026124704,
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
GEOMETRY_INDEXES = tuple(range(6))
SOURCE_PATHS = base.SOURCE_PATHS


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(path)


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_tangential_geometry_rescale_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


class FrozenLinearWithGeometryRescale(nn.Module):
    """Frozen P065 linear map with six positive multiplicative input scales."""

    def __init__(self, source: nn.Linear) -> None:
        super().__init__()
        self.source = deepcopy(source)
        self.source.requires_grad_(False)
        self.register_buffer("geometry_indexes", torch.tensor(GEOMETRY_INDEXES, dtype=torch.long))
        self.log_scale = nn.Parameter(torch.zeros(len(GEOMETRY_INDEXES)))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        geometry = value.index_select(-1, self.geometry_indexes)
        delta_scale = torch.exp(self.log_scale) - 1.0
        geometry_weight = self.source.weight.index_select(1, self.geometry_indexes)
        return self.source(value) + F.linear(geometry * delta_scale, geometry_weight, bias=None)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    active = base._active_input_indexes(source)
    if tuple(active[:6]) != GEOMETRY_INDEXES or tuple(active[6:]) != tuple(range(live.BASE_PERSON_DIM, live.PERSON_DIM)):
        raise RuntimeError(f"P065 active input layout changed: {active}")
    model = deepcopy(source)
    model.exit_expert.person[0] = FrozenLinearWithGeometryRescale(source.exit_expert.person[0])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.exit_expert.person[0].log_scale.requires_grad_(True)
    return model


def _trainable_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_examples(split: str, seed: int, config: Mapping[str, Any]):
    # Parent helper's only protocol-dependent build field is the source-FPS tuple,
    # which is explicitly kept identical here and bound by BASE_HELPER SHA.
    if list(base.PROTOCOL["source_fps"]) != list(PROTOCOL["source_fps"]):
        raise RuntimeError("base/source FPS contract changed")
    return base._build_examples(split, seed, config)


def _pattern_map(split: str, seed: int, config: Mapping[str, Any]):
    return base._pattern_map(split, seed, config)


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("geometry rescale smoke requires CUDA")
    device = torch.device("cuda")
    source, metadata, _ = base._source_model()
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.randn(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator).to(device)
    mask = (torch.rand(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator) > .35).to(device)
    camera = torch.randn(2, 40, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator).to(device)

    source = source.to(device).eval()
    baseline = source(people, mask, camera)
    initial = model(people, mask, camera)
    epoch0_error = float((baseline - initial).abs().max().item())

    test_log_scale = torch.tensor([.20, -.15, .10, -.12, .08, -.05], device=device)
    model.exit_expert.person[0].log_scale.copy_(test_log_scale)
    active = model(people, mask, camera)
    active_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
    entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())

    zeroed = tuple(range(6, live.BASE_PERSON_DIM))
    altered = people.clone()
    altered[..., list(zeroed)] = torch.randn(altered[..., list(zeroed)].shape, generator=generator).to(device) * 20
    zeroed_error = float((active[..., 1, :] - model(altered, mask, camera)[..., 1, :]).abs().max().item())

    future = people.clone()
    future[:, 20:] = torch.randn(future[:, 20:].shape, generator=generator).to(device) * 20
    future_error = float((active[:, :20] - model(future, mask, camera)[:, :20]).abs().max().item())

    perm_people = people.clone(); perm_mask = mask.clone(); pg = torch.Generator().manual_seed(DEBUG_SEED + 2)
    for bi in range(people.shape[0]):
        for ti in range(people.shape[1]):
            for ci in range(len(live.CAMERA_ROLES)):
                order = torch.randperm(live.MAX_PEOPLE, generator=pg).to(device)
                perm_people[bi, ti, ci] = people[bi, ti, ci, order]
                perm_mask[bi, ti, ci] = mask[bi, ti, ci, order]
    permutation_error = float((active - model(perm_people, perm_mask, camera)).abs().max().item())

    wrapper = model.exit_expert.person[0]
    probe = torch.randn(7, live.PERSON_DIM, generator=generator).to(device)
    adjusted = probe.clone()
    adjusted[..., list(GEOMETRY_INDEXES)] *= torch.exp(wrapper.log_scale)
    equivalence_error = float((wrapper(probe) - wrapper.source(adjusted)).abs().max().item())

    first = _candidate_model(base._source_model()[0], DEBUG_SEED)
    torch.randn(1000)
    second = _candidate_model(base._source_model()[0], DEBUG_SEED)
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    trainable = [name for name, parameter in first.named_parameters() if parameter.requires_grad]
    expected = ["exit_expert.person.0.log_scale"]
    if (
        epoch0_error > 1e-6 or active_delta <= 1e-5 or entry_error > 1e-6
        or zeroed_error > 1e-6 or future_error > 1e-6 or permutation_error > 4e-6
        or equivalence_error > 2e-6 or not deterministic or trainable != expected
    ):
        raise RuntimeError(
            "geometry rescale smoke failed "
            f"epoch0={epoch0_error} active={active_delta} entry={entry_error} "
            f"zeroed={zeroed_error} future={future_error} permutation={permutation_error} "
            f"equivalence={equivalence_error} deterministic={deterministic} trainable={trainable}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "active_exit_max_abs_delta": active_delta,
        "entry_max_abs_error_vs_P065": entry_error,
        "zeroed_input_perturbation_max_abs_error": zeroed_error,
        "future_causality_max_abs_error": future_error,
        "person_permutation_max_abs_error": permutation_error,
        "first_layer_exact_rescale_equivalence_max_abs_error": equivalence_error,
        "geometry_indexes": list(GEOMETRY_INDEXES),
        "motion_presence_indexes_frozen": list(range(live.BASE_PERSON_DIM, live.PERSON_DIM)),
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "trainable_parameter_names": trainable,
        "trainable_parameters": sum(parameter.numel() for parameter in first.parameters() if parameter.requires_grad),
        "thresholds": metadata["thresholds"],
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("geometry rescale artifacts already exist")
    source, metadata, digest = base._source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_tangential_geometry_rescale_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": "Can six positive geometry-channel rescalings recover low-score tangential exits without the broad recall/duplicate drift of freer active-input residuals?",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "synthetic_acceptance": ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "architecture": "All P065 weights frozen. Learn six log-scales on exit-person geometry inputs 0..5; scales act only through P065 frozen first-layer weight columns, introducing no new hidden direction. Motion/presence 68..92 and zeroed 6..67 inputs are unchanged.",
        "diagnostic_provenance": "Architecture chosen from post-rejection group ablation receipt active-input-residual-group-ablation-20261106.json. No consumed dev metric is reused for selection or acceptance.",
        "selective_preservation": "Only observable P065-missed tangential exit heatmap windows are free. Tangential turnbacks may suppress but not increase P065 evidence. Broad families are preservation-only.",
        "selection_contract": "Epoch zero eligible. Same strict settled-runtime selection key as the rejected active-input residual: turnback FP, target duplicates/FN/FP, then overall FP/FN, wrong-direction, duplicates and F1.",
        "decoder_contract": "Exact P065 thresholds and prominence; no calibration.",
        "technical_smoke": _technical_smoke(),
        "owner_sources": _source_hashes(),
        "base_helper": {"path": str(BASE_HELPER.relative_to(ROOT)), "sha256": sha256_file(BASE_HELPER)},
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
        raise RuntimeError("geometry rescale freeze binding changed")
    return frozen


def run():
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("geometry rescale fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("geometry rescale requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="tangential-geometry-rescale-v1"):
        _write_state("building_train")
        train = _build_examples("tangential-geometry-rescale-v1-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        _write_state("building_validation", train_worlds=len(train))
        validation = _build_examples("tangential-geometry-rescale-v1-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"])
        source, metadata, digest = base._source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_patterns = _pattern_map("tangential-geometry-rescale-v1-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        val_patterns = _pattern_map("tangential-geometry-rescale-v1-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"])
        train_fit, stats = base._selective_training_examples(source, train, train_patterns, thresholds=thresholds, prominence=prominence, device=device)
        if int(stats["free_observable_exit_misses"]) < int(POPULATION_GATE["train_free_observable_exit_misses_min"]):
            raise RuntimeError(f"geometry rescale population gate failed: {stats}")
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
        state = {"log_scale": model.exit_expert.person[0].log_scale.detach().cpu().clone()}
        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "tangential_geometry_rescale_v1_selected_state", "source_p065_sha256": digest,
            "protocol": PROTOCOL, "selected_epoch": int(selected_epoch), "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key, "state_dict": state, "helper_sha256": sha256_file(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)
        _write_state("building_independent_dev", selected_epoch=int(selected_epoch), selected_state_sha256=selected_sha, selected_validation_runtime_key=selected_key)
        independent = _build_examples("tangential-geometry-rescale-v1-independent-dev", PROTOCOL["independent_dev_seed"], PROTOCOL["independent_dev"])
        dev_patterns = _pattern_map("tangential-geometry-rescale-v1-independent-dev", PROTOCOL["independent_dev_seed"], PROTOCOL["independent_dev"])
        baseline = base._eval_bundle(base._source_model()[0].to(device), independent, dev_patterns, thresholds=thresholds, prominence=prominence, device=device)
        candidate = base._eval_bundle(model, independent, dev_patterns, thresholds=thresholds, prominence=prominence, device=device)
        acceptance = base._accept(baseline, candidate)
        if acceptance["pass"]:
            torch.save({
                "kind": "tangential_geometry_rescale_v1_branch", "source_p065_sha256": digest,
                "protocol": PROTOCOL, "selected_epoch": int(selected_epoch), "selected_state_sha256": selected_sha, "state_dict": state,
            }, BRANCH)
        result = {
            "schema_version": 1, "kind": "passage_tangential_geometry_rescale_v1_result", "date": "2026-11-06",
            "decision": "integrate_runtime_and_freeze_before_reviewed_real" if acceptance["pass"] else "reject_before_reviewed_real",
            "selected_epoch": int(selected_epoch), "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key, "history": history, "adaptation_stats": stats,
            "independent_dev_baseline": baseline, "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance, "technical_smoke": frozen["technical_smoke"],
            "trainable_parameter_names": trainable, "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "selected_state": {"path": str(SELECTED_STATE.relative_to(ROOT)), "sha256": selected_sha},
            "branch": None if not acceptance["pass"] else {"path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)},
            "learned_geometry_scales": [float(value) for value in torch.exp(model.exit_expert.person[0].log_scale.detach().cpu())],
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

