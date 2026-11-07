"""Synthetic-only P065 geometry residual for low-score tangential exits.

P065 already uses box geometry and camera-local motion but intentionally zeros detector
confidence, pose and association columns.  The earlier active-input residual mixed the
six active geometry columns with 25 motion/presence columns.  Its consumed synthetic
ablation showed the target gain survived geometry alone while the motion slice recreated
the broad recall regression.  This challenger tests that unresolved geometry-only branch.

Every P065 parameter stays frozen.  One zero-initialized 64x6 residual reads only the
already-active box geometry columns 0..5 and feeds the existing exit first hidden layer.
Entry, motion/presence inputs, decoder thresholds and settlement remain exact P065.

Only observable synthetic P065-missed tangential exits receive free focal supervision.
Matched tangential turnbacks may suppress but never increase P065 evidence. All broad
families are preservation-only controls. Reviewed-real labels are never used to train,
select or calibrate this challenger.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/tangential-geometry-only-residual-v2-freeze-20261108.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-geometry-only-residual-v2-result-20261108.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/tangential-geometry-only-residual-v2-run-state-20261108.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/tangential-geometry-only-residual-v2-selected-20261108.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/tangential-geometry-only-residual-v2-20261108.pt"
V1_INVALIDATION = ROOT / "pipeline/passage/benchmark/receipts/tangential-geometry-only-residual-v1-source-race-invalidation-20261108.json"
ABLATION_EVIDENCE = ROOT / "pipeline/passage/benchmark/receipts/active-input-residual-group-ablation-20261106.json"
TANGENTIAL_EVIDENCE = ROOT / "pipeline/passage/benchmark/receipts/tangential-edge-independent-family-20261103.json"
FRESH_FIELD_EVIDENCE = ROOT / "pipeline/passage/benchmark/receipts/fresh-trigger-diagnostic-p065-20261108.json"
DEBUG_SEED = 2026131190
PROTOCOL = {
    "train_seed": 2026131121,
    "validation_seed": 2026131122,
    "independent_dev_seed": 2026131123,
    "model_seed": 2026131124,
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
POPULATION_GATE = {"train_free_observable_exit_misses_min": 8}
VALIDATION_GATE = {
    "overall_error_reduction_min": 2,
    "tangential_exit_tp_gain_min": 2,
    "overall_fp_increase_max": 0,
    "overall_precision_regression_max": 0.0,
    "overall_recall_regression_max": 0.0,
    "tangential_exit_fp_increase_max": 0,
    "turnback_fp_increase_max": 0,
    "duplicate_increase_max": 0,
    "wrong_direction_increase_max": 0,
    "broad_family_error_increase_max": 1,
}
ACCEPTANCE = dict(VALIDATION_GATE)
TARGET_FAMILY = "tangential_edge_transfer"
TARGET_POSITIVE_PATTERN = "tangential_edge_exit"
TARGET_NEGATIVE_PATTERN = "tangential_edge_turnback"
SOURCE_PATHS = (
    "pipeline/passage/scene_crossing.py", "pipeline/passage/features.py", "pipeline/passage/settlement.py",
    "pipeline/passage/training/crowded_worlds.py", "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py", "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py", "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py", "pipeline/passage/training/train.py",
    "pipeline/passage/training/worlds.py", "pipeline/tracking/tracktrack.yaml",
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(path)


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _write_state(stage: str, **extra: Any) -> None:
    if FREEZE.is_file():
        _require_freeze()
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_tangential_geometry_only_residual_v2_run_state",
        "date": "2026-11-08",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("geometry-only residual requires directional P065")
    return model, metadata, digest


def _geometry_input_indexes(source: live.SceneCrossingDirectionalModel) -> tuple[int, ...]:
    weight = source.exit_expert.person[0].weight.detach()
    indexes = tuple(range(0, 6))
    if any(not bool((weight[:, index].abs() > 0).any().item()) for index in indexes):
        raise RuntimeError("P065 geometry input contract changed")
    return indexes


class FrozenLinearWithGeometryResidual(nn.Module):
    def __init__(self, source: nn.Linear, active_indexes: Sequence[int]) -> None:
        super().__init__()
        self.source = deepcopy(source)
        self.source.requires_grad_(False)
        self.register_buffer("active_indexes", torch.tensor(tuple(active_indexes), dtype=torch.long))
        self.residual = nn.Linear(len(tuple(active_indexes)), source.out_features, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        selected = value.index_select(-1, self.active_indexes)
        return self.source(value) + self.residual(selected)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = deepcopy(source)
    geometry_indexes = _geometry_input_indexes(source)
    model.exit_expert.person[0] = FrozenLinearWithGeometryResidual(
        source.exit_expert.person[0], geometry_indexes
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.exit_expert.person[0].residual.parameters():
        parameter.requires_grad_(True)
    return model


def _trainable_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_examples(split: str, seed: int, config: Mapping[str, Any]):
    return training.build_examples(
        split=split, scale=float(config["scale"]), seed=int(seed),
        multi_crossing=int(config["multi_crossing"]), continuous_stream=int(config["continuous_stream"]),
        local_multiplicity=int(config["local_multiplicity"]), handoff_robustness=int(config["handoff_robustness"]),
        dense_crowd=int(config["dense_crowd"]), tangential_edge_transfer=int(config["tangential_edge_transfer"]),
        source_fps_values=tuple(float(value) for value in PROTOCOL["source_fps"]),
        dataset_workers=recommended_dataset_workers(), supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _counts(config: Mapping[str, Any]):
    counts = DEFAULT_COUNTS.scaled(float(config["scale"]))
    for name in ("multi_crossing", "continuous_stream", "local_multiplicity", "handoff_robustness", "dense_crowd", "tangential_edge_transfer"):
        value = int(config[name])
        if value:
            counts = replace(counts, **{name: value})
    return counts


def _pattern_map(split: str, seed: int, config: Mapping[str, Any]):
    items = build_curriculum(split=split, counts=_counts(config), base_seed=int(seed))
    return {str(item.world.world_id): str(getattr(item.world, "pattern", item.family)) for item in items}


@torch.inference_mode()
def _selective_training_examples(source, examples: Sequence[training.SceneCrossingExample], pattern_by_world: Mapping[str, str], *, thresholds, prominence, device):
    logits_rows = training._logits_for_examples(source.to(device), examples, device=device)
    output = []
    stats = {"target_positive_worlds": 0, "target_negative_worlds": 0, "broad_preservation_only_worlds": 0, "free_observable_exit_misses": 0, "free_timesteps": 0}
    exit_index = live.DIRECTIONS.index("exit")
    for example, logits in zip(examples, logits_rows, strict=True):
        pattern = pattern_by_world.get(example.world_id, "")
        if example.family != TARGET_FAMILY:
            mode = torch.full((len(example.timestamps_ms),), training.SOURCE_PRESERVATION_FULL, dtype=torch.uint8)
            output.append(replace(example, event_supervision_mask=torch.zeros_like(example.event_supervision_mask), source_preservation_mode=mode))
            stats["broad_preservation_only_worlds"] += 1
            continue
        if pattern == TARGET_NEGATIVE_PATTERN:
            mode = torch.full((len(example.timestamps_ms),), training.SOURCE_PRESERVATION_NOINCREASE, dtype=torch.uint8)
            output.append(replace(example, source_preservation_mode=mode))
            stats["target_negative_worlds"] += 1
            continue
        if pattern != TARGET_POSITIVE_PATTERN:
            raise RuntimeError(f"unexpected tangential target pattern: {pattern}")
        stats["target_positive_worlds"] += 1
        events = training._events_for_logits(example, logits, thresholds=thresholds, peak_prominence=prominence)
        _pairs, _matched_events, matched_truth = _match_events_to_truth(events, example.truth_events, event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS)
        mode = torch.full((len(example.timestamps_ms),), training.SOURCE_PRESERVATION_FULL, dtype=torch.uint8)
        supervision = torch.zeros_like(example.event_supervision_mask)
        for truth_index, truth in enumerate(example.truth_events):
            if truth_index in matched_truth or truth.direction != "exit" or truth.key not in example.observable_event_keys:
                continue
            center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
            free = (example.timestamps_ms - center).abs() <= float(training.EVENT_HEATMAP_RADIUS_MS) + 1e-9
            if not bool(free.any().item()):
                continue
            mode[free] = training.SOURCE_PRESERVATION_NONE
            supervision[free, exit_index, :] = example.event_supervision_mask[free, exit_index, :]
            stats["free_observable_exit_misses"] += 1
        stats["free_timesteps"] += int((mode == training.SOURCE_PRESERVATION_NONE).sum().item())
        output.append(replace(example, event_supervision_mask=supervision, source_preservation_mode=mode))
    return output, stats


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "confusion": dict(metrics["confusion"]), "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]), "f1": float(metrics["f1"]),
        "duplicates": int(metrics["duplicates"]), "wrong_direction": int(metrics["wrong_direction"]),
        "by_family": {family: dict(row) for family, row in (metrics.get("by_family") or {}).items()},
    }


def _eval_subset(model, examples, *, thresholds, prominence, device):
    return _compact(training.evaluate(model, examples, thresholds=thresholds, peak_prominence=prominence, device=device))


def _eval_bundle(model, examples, pattern_by_world, *, thresholds, prominence, device):
    exits = [example for example in examples if pattern_by_world.get(example.world_id) == TARGET_POSITIVE_PATTERN]
    turnbacks = [example for example in examples if pattern_by_world.get(example.world_id) == TARGET_NEGATIVE_PATTERN]
    if not exits or not turnbacks:
        raise RuntimeError("tangential evaluation population is incomplete")
    return {
        "overall": _eval_subset(model, examples, thresholds=thresholds, prominence=prominence, device=device),
        "tangential_exit": _eval_subset(model, exits, thresholds=thresholds, prominence=prominence, device=device),
        "tangential_turnback": _eval_subset(model, turnbacks, thresholds=thresholds, prominence=prominence, device=device),
        "tangential_exit_worlds": len(exits), "tangential_turnback_worlds": len(turnbacks),
    }


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = (metrics.get("by_family") or {}).get(family) or {}
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _budget_key(base_bundle, candidate_bundle, contract):
    base = base_bundle["overall"]
    candidate = candidate_bundle["overall"]
    bt = base_bundle["tangential_exit"]
    ct = candidate_bundle["tangential_exit"]
    bc = base_bundle["tangential_turnback"]
    cc = candidate_bundle["tangential_turnback"]
    b = base["confusion"]
    c = candidate["confusion"]
    btc = bt["confusion"]
    ctc = ct["confusion"]

    def excess(delta: int, allowed: int) -> int:
        return max(0, int(delta) - int(allowed))

    safety = [
        excess(int(c["fp"]) - int(b["fp"]), contract["overall_fp_increase_max"]),
        excess(int(candidate["duplicates"]) - int(base["duplicates"]), contract["duplicate_increase_max"]),
        excess(int(candidate["wrong_direction"]) - int(base["wrong_direction"]), contract["wrong_direction_increase_max"]),
        max(0, int(b["tp"]) - int(c["tp"])),
        excess(int(ctc["fp"]) - int(btc["fp"]), contract["tangential_exit_fp_increase_max"]),
        excess(int(cc["confusion"]["fp"]) - int(bc["confusion"]["fp"]), contract["turnback_fp_increase_max"]),
    ]
    for family in ("dense_crowd", "local_multiplicity", "multi_crossing", "continuous_stream"):
        safety.append(
            excess(
                _family_error(candidate, family) - _family_error(base, family),
                contract["broad_family_error_increase_max"],
            )
        )

    target_gain = int(ctc["tp"]) - int(btc["tp"])
    error_reduction = (
        int(b["fp"]) + int(b["fn"]) - int(c["fp"]) - int(c["fn"])
    )
    deficits = [
        max(0, int(contract["tangential_exit_tp_gain_min"]) - target_gain),
        max(0, int(contract["overall_error_reduction_min"]) - error_reduction),
    ]
    return tuple(float(value) for value in (
        max(safety, default=0),
        sum(safety),
        *safety,
        max(deficits, default=0),
        sum(deficits),
        *deficits,
        -target_gain,
        -error_reduction,
        int(c["fp"]),
        int(candidate["duplicates"]),
        int(candidate["wrong_direction"]),
    ))


def _selection_key(model, examples, pattern_by_world, *, baseline_bundle, thresholds, prominence, device):
    bundle = _eval_bundle(model, examples, pattern_by_world, thresholds=thresholds, prominence=prominence, device=device)
    return _budget_key(baseline_bundle, bundle, VALIDATION_GATE)


def _accept(base_bundle, candidate_bundle, contract=ACCEPTANCE):
    base, candidate = base_bundle["overall"], candidate_bundle["overall"]
    bt, ct = base_bundle["tangential_exit"], candidate_bundle["tangential_exit"]
    bc, cc = base_bundle["tangential_turnback"], candidate_bundle["tangential_turnback"]
    b, c = base["confusion"], candidate["confusion"]; btc, ctc = bt["confusion"], ct["confusion"]
    checks = {
        "overall_error_reduction": int(b["fp"])+int(b["fn"])-int(c["fp"])-int(c["fn"]) >= contract["overall_error_reduction_min"],
        "tangential_exit_tp_gain": int(ctc["tp"]) >= int(btc["tp"]) + contract["tangential_exit_tp_gain_min"],
        "overall_fp": int(c["fp"]) <= int(b["fp"]) + contract["overall_fp_increase_max"],
        "overall_precision": float(candidate["precision"]) >= float(base["precision"]) - contract["overall_precision_regression_max"],
        "overall_recall": float(candidate["recall"]) >= float(base["recall"]) - contract["overall_recall_regression_max"],
        "tangential_exit_fp": int(ctc["fp"]) <= int(btc["fp"]) + contract["tangential_exit_fp_increase_max"],
        "turnback_fp": int(cc["confusion"]["fp"]) <= int(bc["confusion"]["fp"]) + contract["turnback_fp_increase_max"],
        "duplicates": int(candidate["duplicates"]) <= int(base["duplicates"]) + contract["duplicate_increase_max"],
        "wrong_direction": int(candidate["wrong_direction"]) <= int(base["wrong_direction"]) + contract["wrong_direction_increase_max"],
    }
    for family in ("dense_crowd", "local_multiplicity", "multi_crossing", "continuous_stream"):
        checks[f"{family}_error"] = _family_error(candidate, family) <= _family_error(base, family) + contract["broad_family_error_increase_max"]
    return {"pass": all(checks.values()), "checks": checks}


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("geometry-only residual smoke requires CUDA")
    device = torch.device("cuda")
    source, metadata, _ = _source_model(); geometry_indexes = _geometry_input_indexes(source)
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.randn(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator).to(device)
    mask = (torch.rand(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator) > .35).to(device)
    camera = torch.randn(2, 40, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator).to(device)
    baseline = source.to(device)(people, mask, camera); initial = model(people, mask, camera); epoch0 = float((baseline-initial).abs().max())
    model.exit_expert.person[0].residual.weight.normal_(0, .02)
    active = model(people, mask, camera); active_delta = float((active[...,1,:]-baseline[...,1,:]).abs().max()); entry_error=float((active[...,0,:]-baseline[...,0,:]).abs().max())
    zero_columns = tuple(range(6, live.BASE_PERSON_DIM))
    altered = people.clone(); altered[..., list(zero_columns)] = torch.randn(altered[..., list(zero_columns)].shape, generator=generator).to(device)*20
    excluded_error=float((active[...,1,:]-model(altered,mask,camera)[...,1,:]).abs().max())
    motion_columns = tuple(range(live.BASE_PERSON_DIM, live.PERSON_DIM))
    future=people.clone(); future[:,20:]=torch.randn(future[:,20:].shape,generator=generator).to(device)*20; future_error=float((active[:,:20]-model(future,mask,camera)[:,:20]).abs().max())
    perm_people=people.clone(); perm_mask=mask.clone(); pg=torch.Generator().manual_seed(DEBUG_SEED+2)
    for bi in range(people.shape[0]):
        for ti in range(people.shape[1]):
            for ci in range(len(live.CAMERA_ROLES)):
                order=torch.randperm(live.MAX_PEOPLE,generator=pg).to(device); perm_people[bi,ti,ci]=people[bi,ti,ci,order]; perm_mask[bi,ti,ci]=mask[bi,ti,ci,order]
    permutation_error=float((active-model(perm_people,perm_mask,camera)).abs().max())
    first=_candidate_model(_source_model()[0],DEBUG_SEED); torch.randn(1000); second=_candidate_model(_source_model()[0],DEBUG_SEED)
    deterministic=_trainable_digest(first)==_trainable_digest(second); trainable=[name for name,p in first.named_parameters() if p.requires_grad]
    expected_name="exit_expert.person.0.residual.weight"
    trainable_parameters=sum(p.numel() for p in first.parameters() if p.requires_grad)
    wrapper_indexes = tuple(int(value) for value in model.exit_expert.person[0].active_indexes.tolist())
    if epoch0>1e-6 or active_delta<=1e-5 or entry_error>1e-6 or excluded_error>1e-6 or future_error>1e-6 or permutation_error>4e-6 or not deterministic or trainable != [expected_name] or trainable_parameters != 384 or wrapper_indexes != geometry_indexes:
        raise RuntimeError(f"geometry-only smoke failed epoch0={epoch0} active={active_delta} entry={entry_error} excluded={excluded_error} future={future_error} permutation={permutation_error} deterministic={deterministic} trainable={trainable} params={trainable_parameters} indexes={wrapper_indexes}")
    return {"epoch0_max_abs_error_vs_P065":epoch0,"active_exit_max_abs_delta":active_delta,"entry_max_abs_error_vs_P065":entry_error,"zeroed_input_perturbation_max_abs_error":excluded_error,"future_causality_max_abs_error":future_error,"person_permutation_max_abs_error":permutation_error,"geometry_input_indexes":list(geometry_indexes),"motion_presence_indexes_excluded_from_residual":list(motion_columns),"zeroed_input_indexes":list(zero_columns),"same_seed_trainable_digest_equal_after_rng_consumption":deterministic,"trainable_parameter_names":trainable,"trainable_parameters":trainable_parameters,"thresholds":metadata["thresholds"]}


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("geometry-only residual artifacts already exist")
    source, metadata, digest = _source_model(); geometry_indexes=_geometry_input_indexes(source)
    evidence = {
        "group_ablation": {"path": str(ABLATION_EVIDENCE.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(ABLATION_EVIDENCE)},
        "tangential_family": {"path": str(TANGENTIAL_EVIDENCE.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(TANGENTIAL_EVIDENCE)},
        "fresh_field_census": {"path": str(FRESH_FIELD_EVIDENCE.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(FRESH_FIELD_EVIDENCE)},
    }
    payload={"schema_version":1,"kind":"passage_tangential_geometry_only_residual_v2_freeze","date":"2026-11-08","status":"frozen_before_fresh_synthetic_generation","question":"Can a zero-initialized residual on only P065's six active box-geometry inputs recover supported low-score tangential exits without the broad recall regression caused by the earlier motion/presence residual?","protocol":PROTOCOL,"population_gate":POPULATION_GATE,"validation_gate":VALIDATION_GATE,"independent_dev_acceptance":ACCEPTANCE,"source_p065":{"path":str(SOURCE.relative_to(ROOT)),"sha256":digest},"architecture":"All P065 weights frozen. Add one zero-initialized 64x6 residual into the exit expert first person layer using only geometry columns 0..5. Frozen P065 still reads its existing motion/presence inputs, but the new residual cannot read them. Entry is exact P065.","geometry_input_contract":{"indexes":list(geometry_indexes),"motion_presence_residual_excluded":True,"p065_zeroed_inputs_preserved":True},"selective_preservation":"Only observable P065-missed tangential exit heatmap windows are free. Tangential turnbacks may suppress but not increase P065 evidence. Broad families are preservation-only.","selection_contract":"Epoch zero eligible. Safety-budget excess is ranked before required tangential TP and overall error reduction. Independent dev remains unopened unless the selected validation state passes the frozen gate.","decoder_contract":"Exact P065 thresholds and prominence; no calibration.","technical_smoke":_technical_smoke(),"owner_sources":_source_hashes(),"evidence":evidence,"antecedent":{"v1_invalidation":{"path":str(V1_INVALIDATION.relative_to(ROOT)).replace("\\", "/"),"sha256":sha256_file(V1_INVALIDATION)},"change":"fresh seeds and clean committed-helper freeze only; architecture, data families, gates, decoder and optimization protocol unchanged"},"reviewed_real_used_for_trial_selection":True,"reviewed_real_used_for_parameter_or_gate_selection":False,"production_action":"none_P065_retained","helper_sha256":sha256_file(Path(__file__)),"source_thresholds":metadata["thresholds"],"source_peak_prominence":float(metadata["architecture"]["peak_prominence"])}
    _write_json(FREEZE,payload); return payload


def _require_freeze():
    frozen=json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256")!=sha256_file(Path(__file__)) or frozen.get("owner_sources")!=_source_hashes() or frozen.get("source_p065",{}).get("sha256")!=sha256_file(SOURCE):
        raise RuntimeError("geometry-only residual freeze binding changed")
    if frozen.get("protocol") != PROTOCOL or frozen.get("validation_gate") != VALIDATION_GATE or frozen.get("independent_dev_acceptance") != ACCEPTANCE:
        raise RuntimeError("geometry-only residual frozen protocol changed")
    for name, path in (("group_ablation", ABLATION_EVIDENCE), ("tangential_family", TANGENTIAL_EVIDENCE), ("fresh_field_census", FRESH_FIELD_EVIDENCE)):
        if frozen.get("evidence", {}).get(name, {}).get("sha256") != sha256_file(path):
            raise RuntimeError(f"geometry-only evidence changed: {name}")
    if frozen.get("antecedent", {}).get("v1_invalidation", {}).get("sha256") != sha256_file(V1_INVALIDATION):
        raise RuntimeError("geometry-only v1 invalidation changed")
    return frozen


def run():
    frozen=_require_freeze()
    if any(path.exists() for path in (RESULT,RUN_STATE,SELECTED_STATE,BRANCH)):
        raise RuntimeError("geometry-only residual fresh artifacts already exist")
    if not torch.cuda.is_available(): raise RuntimeError("geometry-only residual requires CUDA")
    device=torch.device("cuda")
    with exclusive_heavy_job(ROOT,action="tangential-geometry-only-residual-v2"):
        _write_state("building_train"); train=_build_examples("tangential-geometry-only-residual-v2-train",PROTOCOL["train_seed"],PROTOCOL["train"])
        _write_state("building_validation",train_worlds=len(train)); validation=_build_examples("tangential-geometry-only-residual-v2-validation",PROTOCOL["validation_seed"],PROTOCOL["validation"])
        source,metadata,digest=_source_model(); thresholds=tuple(tuple(float(v) for v in row) for row in metadata["thresholds"]); prominence=float(metadata["architecture"]["peak_prominence"])
        train_patterns=_pattern_map("tangential-geometry-only-residual-v2-train",PROTOCOL["train_seed"],PROTOCOL["train"]); val_patterns=_pattern_map("tangential-geometry-only-residual-v2-validation",PROTOCOL["validation_seed"],PROTOCOL["validation"])
        train_fit,stats=_selective_training_examples(source,train,train_patterns,thresholds=thresholds,prominence=prominence,device=device)
        if int(stats["free_observable_exit_misses"])<int(POPULATION_GATE["train_free_observable_exit_misses_min"]): raise RuntimeError(f"geometry-only population gate failed: {stats}")
        validation_baseline=_eval_bundle(source.to(device),validation,val_patterns,thresholds=thresholds,prominence=prominence,device=device)
        model=_candidate_model(_source_model()[0],PROTOCOL["model_seed"]); trainable=[name for name,p in model.named_parameters() if p.requires_grad]
        _write_state("training",train_worlds=len(train),validation_worlds=len(validation),adaptation_stats=stats,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        model,selected_epoch,selected_loss,history=training.train_model(train_fit,validation,model_seed=PROTOCOL["model_seed"],epochs=PROTOCOL["epochs"],batch_size=PROTOCOL["batch_size"],learning_rate=PROTOCOL["learning_rate"],device=device,initial_model=model,source_preservation_weight=PROTOCOL["source_preservation_weight"],selection_key_fn=lambda candidate:_selection_key(candidate,validation,val_patterns,baseline_bundle=validation_baseline,thresholds=thresholds,prominence=prominence,device=device))
        validation_candidate=_eval_bundle(model,validation,val_patterns,thresholds=thresholds,prominence=prominence,device=device)
        selected_key=list(_budget_key(validation_baseline,validation_candidate,VALIDATION_GATE))
        validation_gate=_accept(validation_baseline,validation_candidate,contract=VALIDATION_GATE)
        common={"schema_version":1,"kind":"passage_tangential_geometry_only_residual_v2_result","date":"2026-11-08","selected_epoch":int(selected_epoch),"selected_validation_loss":float(selected_loss),"selected_validation_runtime_key":selected_key,"history":history,"adaptation_stats":stats,"validation_baseline":validation_baseline,"validation_candidate":validation_candidate,"validation_gate":validation_gate,"technical_smoke":frozen["technical_smoke"],"trainable_parameter_names":trainable,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"reviewed_real_used":False,"production_action":"none_P065_retained","helper_sha256":sha256_file(Path(__file__))}
        if not validation_gate["pass"]:
            result={**common,"decision":"reject_before_independent_dev","independent_dev_generated":False,"seed_disposition":"train/validation/model seeds consumed; independent-dev seed remains unopened"}
            _write_json(RESULT,result); _write_state("completed",decision=result["decision"],selected_epoch=int(selected_epoch)); return result

        state={"residual.weight":model.exit_expert.person[0].residual.weight.detach().cpu().clone()}
        SELECTED_STATE.parent.mkdir(parents=True,exist_ok=True); torch.save({"kind":"tangential_geometry_only_residual_v2_selected_state","source_p065_sha256":digest,"protocol":PROTOCOL,"selected_epoch":int(selected_epoch),"selected_validation_loss":float(selected_loss),"selected_validation_runtime_key":selected_key,"state_dict":state,"helper_sha256":sha256_file(Path(__file__))},SELECTED_STATE); selected_sha=sha256_file(SELECTED_STATE)
        _write_state("building_independent_dev",selected_epoch=int(selected_epoch),selected_state_sha256=selected_sha,selected_validation_runtime_key=selected_key)
        independent=_build_examples("tangential-geometry-only-residual-v2-independent-dev",PROTOCOL["independent_dev_seed"],PROTOCOL["independent_dev"]); dev_patterns=_pattern_map("tangential-geometry-only-residual-v2-independent-dev",PROTOCOL["independent_dev_seed"],PROTOCOL["independent_dev"])
        baseline=_eval_bundle(_source_model()[0].to(device),independent,dev_patterns,thresholds=thresholds,prominence=prominence,device=device); candidate=_eval_bundle(model,independent,dev_patterns,thresholds=thresholds,prominence=prominence,device=device); acceptance=_accept(baseline,candidate)
        if acceptance["pass"]: torch.save({"kind":"tangential_geometry_only_residual_v2_branch","source_p065_sha256":digest,"protocol":PROTOCOL,"selected_epoch":int(selected_epoch),"selected_state_sha256":selected_sha,"state_dict":state},BRANCH)
        result={**common,"decision":"integrate_runtime_and_freeze_before_reviewed_real" if acceptance["pass"] else "reject_before_reviewed_real","selected_state":{"path":str(SELECTED_STATE.relative_to(ROOT)),"sha256":selected_sha},"independent_dev_baseline":baseline,"independent_dev_candidate":candidate,"synthetic_acceptance":acceptance,"branch":None if not acceptance["pass"] else {"path":str(BRANCH.relative_to(ROOT)),"sha256":sha256_file(BRANCH)},"seed_disposition":"train/validation/independent-dev/model seeds consumed; do not reuse"}
        _write_json(RESULT,result); _write_state("completed",decision=result["decision"],selected_epoch=int(selected_epoch)); return result


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--freeze",action="store_true"); parser.add_argument("--smoke",action="store_true"); args=parser.parse_args()
    if args.smoke: print(json.dumps(_technical_smoke(),indent=2,sort_keys=True)); return
    if args.freeze: print(json.dumps(freeze(),indent=2,sort_keys=True)); return
    result=run(); print(json.dumps({"decision":result["decision"],"selected_epoch":result["selected_epoch"],"synthetic_acceptance":result["synthetic_acceptance"],"result":str(RESULT)},indent=2,sort_keys=True))


if __name__ == "__main__": main()

