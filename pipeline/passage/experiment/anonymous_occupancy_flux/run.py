"""Synthetic-only anonymous occupancy-flux challenger for crowded exits.

Long/lagged anonymous set history can recover sequential exits, but the same
set representation reacts strongly to merge/split churn and re-arms duplicate
peaks.  This challenger removes learned person correspondence entirely.  Each
camera frame becomes a coarse 4x4 envelope of active bounding-box occupancy;
the branch sees only current-minus-800ms occupancy.  Slot reorder and exact
duplicate fragments are therefore invisible to the added representation.

P065 entry/current-frame exit functions, thresholds, prominence and settlement
stay frozen.  A single zero-initialized 16->64 projection is the only trainable
parameter.  Training/calibration are synthetic only and reviewed real is closed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.history_step_delta_selective_preservation import run as base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
BASE_HELPER = Path(base.__file__).resolve()
PROBE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-occupancy-flux-representation-probe-v1-20261106.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-occupancy-flux-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/anonymous-occupancy-flux-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-occupancy-flux-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/anonymous-occupancy-flux-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/anonymous-occupancy-flux-v1-20261106.pt"

GRID_SIZE = 4
GRID_CELLS = GRID_SIZE * GRID_SIZE
LAG_STEPS = 16
DEBUG_SEED = 2026125990
PROTOCOL = {
    "train_seed": 2026125901,
    "validation_seed": 2026125902,
    "independent_dev_seed": 2026125903,
    "model_seed": 2026125904,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 2e-4,
    "source_preservation_weight": 0.25,
    "training_device": "cuda",
    "grid_size": GRID_SIZE,
    "lag_steps": LAG_STEPS,
    "occupancy_rule": "per_cell_max_bbox_overlap_fraction",
    "source_fps": [15.0, 20.0, 30.0],
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {
        "scale": 0.01, "multi_crossing": 32, "continuous_stream": 12,
        "local_multiplicity": 48, "handoff_robustness": 0,
        "dense_crowd": 192, "tangential_edge_transfer": 16,
    },
    "validation": {
        "scale": 0.005, "multi_crossing": 16, "continuous_stream": 6,
        "local_multiplicity": 24, "handoff_robustness": 0,
        "dense_crowd": 96, "tangential_edge_transfer": 8,
    },
    "independent_dev": {
        "scale": 0.005, "multi_crossing": 16, "continuous_stream": 6,
        "local_multiplicity": 24, "handoff_robustness": 0,
        "dense_crowd": 96, "tangential_edge_transfer": 8,
    },
}
POPULATION_GATE = dict(base.POPULATION_GATE)
ACCEPTANCE = dict(base.ACCEPTANCE)
VALIDATION_GATE = {
    "sequential_exit_tp_gain_min": 1,
    "sequential_exit_fp_increase_max": 0,
    "sequential_exit_duplicate_increase_max": 0,
    "duplicate_increase_max": 0,
    "dense_fp_increase_max": 1,
    "overall_precision_regression_max": 0.0,
    "overall_recall_regression_max": 0.0,
    "wrong_direction_increase_max": 0,
}
SOURCE_PATHS = base.SOURCE_PATHS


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
        "kind": "passage_anonymous_occupancy_flux_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("occupancy-flux challenger requires directional P065")
    return model, metadata, digest


class AnonymousOccupancyFluxDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 plus one identity-free spatial-envelope delta on exit only."""

    def __init__(self) -> None:
        super().__init__()
        self.occupancy_camera = nn.Linear(GRID_CELLS, live.CAMERA_EMBED_DIM, bias=False)
        nn.init.zeros_(self.occupancy_camera.weight)
        edges = torch.linspace(0.0, 1.0, GRID_SIZE + 1)
        left, top, right, bottom = [], [], [], []
        for gy in range(GRID_SIZE):
            for gx in range(GRID_SIZE):
                left.append(float(edges[gx]))
                right.append(float(edges[gx + 1]))
                top.append(float(edges[gy]))
                bottom.append(float(edges[gy + 1]))
        self.register_buffer("cell_left", torch.tensor(left), persistent=False)
        self.register_buffer("cell_top", torch.tensor(top), persistent=False)
        self.register_buffer("cell_right", torch.tensor(right), persistent=False)
        self.register_buffer("cell_bottom", torch.tensor(bottom), persistent=False)

    @staticmethod
    def _lagged(value: torch.Tensor, lag: int) -> torch.Tensor:
        output = torch.zeros_like(value)
        if lag < value.shape[1]:
            output[:, lag:] = value[:, :-lag]
        return output

    def _occupancy(self, people: torch.Tensor, people_mask: torch.Tensor) -> torch.Tensor:
        # Only P065-active normalized box geometry 0..3 enters this branch.
        cx, cy = people[..., 0:1], people[..., 1:2]
        width = people[..., 2:3].clamp_min(0.0)
        height = people[..., 3:4].clamp_min(0.0)
        x1, x2 = cx - width * 0.5, cx + width * 0.5
        y1, y2 = cy - height * 0.5, cy + height * 0.5
        left = self.cell_left.to(dtype=people.dtype)
        top = self.cell_top.to(dtype=people.dtype)
        right = self.cell_right.to(dtype=people.dtype)
        bottom = self.cell_bottom.to(dtype=people.dtype)
        overlap_x = (torch.minimum(x2, right) - torch.maximum(x1, left)).clamp_min(0.0)
        overlap_y = (torch.minimum(y2, bottom) - torch.maximum(y1, top)).clamp_min(0.0)
        cell_area = (right - left) * (bottom - top)
        footprint = (overlap_x * overlap_y / cell_area).clamp(0.0, 1.0)
        footprint = footprint.masked_fill(~people_mask.unsqueeze(-1), 0.0)
        # Max envelope makes slot reorder and an exact duplicate fragment neutral.
        return footprint.max(dim=-2).values

    def _occupancy_delta(self, people: torch.Tensor, people_mask: torch.Tensor) -> torch.Tensor:
        current = self._occupancy(people, people_mask)
        previous = self._lagged(current, LAG_STEPS)
        delta = current - previous
        if LAG_STEPS >= delta.shape[1]:
            return torch.zeros_like(delta)
        delta = delta.clone()
        delta[:, :LAG_STEPS] = 0.0
        return delta

    def _exit_hidden(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.exit_expert.person(people)
        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=-2)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=-2).values
        maximum = torch.where(
            people_mask.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum)
        )
        slots = self.exit_expert.person_set(encoded, people_mask).flatten(start_dim=-2)
        current = torch.cat((summed, mean, maximum, slots, camera_meta), dim=-1)
        flux = self._occupancy_delta(people, people_mask)
        camera = torch.relu(self.exit_expert.camera[0](current) + self.occupancy_camera(flux))
        hidden = self.exit_expert.joint(camera.flatten(start_dim=-2)).transpose(1, 2)
        for block in self.exit_expert.temporal:
            hidden = block(hidden)
        return hidden.transpose(1, 2)

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., live.BASE_PERSON_DIM] != -2.0)
        entry = live.SceneCrossingModel.forward(
            self, people, entry_mask, camera_meta, lifecycle_events
        )[..., 0, :]
        exit_hidden = self._exit_hidden(people, people_mask, camera_meta)
        exit_logits = self.exit_expert.head(exit_hidden).reshape(
            *exit_hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )[..., 1, :]
        return torch.stack((entry, exit_logits), dim=-2)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = AnonymousOccupancyFluxDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    if set(loaded.missing_keys) != {"occupancy_camera.weight"} or loaded.unexpected_keys:
        raise RuntimeError(
            f"unexpected P065->occupancy-flux load: missing={loaded.missing_keys} "
            f"unexpected={loaded.unexpected_keys}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.occupancy_camera.weight.requires_grad_(True)
    return model


def _trainable_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_examples(split: str, seed: int, config: Mapping[str, Any]):
    return training.build_examples(
        split=split,
        scale=float(config["scale"]),
        seed=int(seed),
        multi_crossing=int(config["multi_crossing"]),
        continuous_stream=int(config["continuous_stream"]),
        local_multiplicity=int(config["local_multiplicity"]),
        handoff_robustness=int(config["handoff_robustness"]),
        dense_crowd=int(config["dense_crowd"]),
        tangential_edge_transfer=int(config["tangential_edge_transfer"]),
        source_fps_values=tuple(float(value) for value in PROTOCOL["source_fps"]),
        dataset_workers=base.recommended_dataset_workers(),
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _pattern_map(split: str, seed: int, config: Mapping[str, Any]):
    return base._pattern_map(split, seed, config)


def _validation_gate(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b, c = baseline["overall"], candidate["overall"]
    sb, sc = baseline["sequential_exit"], candidate["sequential_exit"]
    bc, cc = b["confusion"], c["confusion"]
    sbc, scc = sb["confusion"], sc["confusion"]
    dense_b = (b.get("by_family") or {}).get("dense_crowd") or {}
    dense_c = (c.get("by_family") or {}).get("dense_crowd") or {}
    checks = {
        "sequential_exit_tp_gain": int(scc["tp"]) >= int(sbc["tp"]) + VALIDATION_GATE["sequential_exit_tp_gain_min"],
        "sequential_exit_fp": int(scc["fp"]) <= int(sbc["fp"]) + VALIDATION_GATE["sequential_exit_fp_increase_max"],
        "sequential_exit_duplicates": int(sc["duplicates"]) <= int(sb["duplicates"]) + VALIDATION_GATE["sequential_exit_duplicate_increase_max"],
        "duplicates": int(c["duplicates"]) <= int(b["duplicates"]) + VALIDATION_GATE["duplicate_increase_max"],
        "dense_fp": int(dense_c.get("fp", 0)) <= int(dense_b.get("fp", 0)) + VALIDATION_GATE["dense_fp_increase_max"],
        "overall_precision": float(c["precision"]) >= float(b["precision"]) - VALIDATION_GATE["overall_precision_regression_max"],
        "overall_recall": float(c["recall"]) >= float(b["recall"]) - VALIDATION_GATE["overall_recall_regression_max"],
        "wrong_direction": int(c["wrong_direction"]) <= int(b["wrong_direction"]) + VALIDATION_GATE["wrong_direction_increase_max"],
    }
    return {"pass": all(checks.values()), "checks": checks}


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("occupancy-flux smoke requires CUDA")
    device = torch.device("cuda")
    source, metadata, _ = _source_model()
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.zeros(
        2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM,
        device=device,
    )
    people[..., 0] = torch.rand(people[..., 0].shape, generator=generator).to(device)
    people[..., 1] = torch.rand(people[..., 1].shape, generator=generator).to(device)
    people[..., 2] = (torch.rand(people[..., 2].shape, generator=generator).to(device) * 0.25 + 0.04)
    people[..., 3] = (torch.rand(people[..., 3].shape, generator=generator).to(device) * 0.35 + 0.08)
    mask = (
        torch.rand(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator)
        > 0.35
    ).to(device)
    camera = torch.randn(
        2, 40, len(live.CAMERA_ROLES), live.CAMERA_META_DIM,
        generator=generator,
    ).to(device)
    baseline = source.to(device).eval()(people, mask, camera)
    initial = model(people, mask, camera)
    epoch0_error = float((baseline - initial).abs().max().item())

    flux = model._occupancy_delta(people, mask)
    stable_people = people[:, :1].expand(-1, 40, -1, -1, -1).contiguous()
    stable_mask = mask[:, :1].expand(-1, 40, -1, -1).contiguous()
    stable_flux = model._occupancy_delta(stable_people, stable_mask)
    stable_error = float(stable_flux[:, LAG_STEPS:].abs().max().item())
    unready_error = float(stable_flux[:, :LAG_STEPS].abs().max().item())

    # Person-slot permutation must not change the occupancy envelope or output.
    perm_people, perm_mask = people.clone(), mask.clone()
    pg = torch.Generator().manual_seed(DEBUG_SEED + 2)
    for bi in range(people.shape[0]):
        for ti in range(people.shape[1]):
            for ci in range(len(live.CAMERA_ROLES)):
                order = torch.randperm(live.MAX_PEOPLE, generator=pg).to(device)
                perm_people[bi, ti, ci] = people[bi, ti, ci, order]
                perm_mask[bi, ti, ci] = mask[bi, ti, ci, order]
    permutation_flux_error = float((flux - model._occupancy_delta(perm_people, perm_mask)).abs().max().item())

    # Exact duplicate geometry in a second slot is neutral under max-envelope pooling.
    one = torch.zeros_like(people[:1, :20])
    one_mask = torch.zeros_like(mask[:1, :20])
    one[..., 0, 0, 0] = 0.35
    one[..., 0, 0, 1] = 0.55
    one[..., 0, 0, 2] = 0.18
    one[..., 0, 0, 3] = 0.28
    one_mask[..., 0, 0] = True
    duplicate = one.clone()
    duplicate_mask = one_mask.clone()
    duplicate[..., 0, 1, :4] = one[..., 0, 0, :4]
    duplicate_mask[..., 0, 1] = True
    duplicate_error = float((model._occupancy(one, one_mask) - model._occupancy(duplicate, duplicate_mask)).abs().max().item())

    with torch.no_grad():
        model.occupancy_camera.weight.normal_(0.0, 0.025)
    active = model(people, mask, camera)
    active_exit_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
    entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())

    zeroed = tuple(range(6, live.BASE_PERSON_DIM))
    altered = people.clone()
    altered[..., list(zeroed)] = torch.randn(
        altered[..., list(zeroed)].shape, generator=generator,
    ).to(device) * 20.0
    altered_output = model(altered, mask, camera)
    altered_source = source(altered, mask, camera)
    zeroed_exit_error = float(
        (active[..., 1, :] - altered_output[..., 1, :]).abs().max().item()
    )
    altered_entry_error = float(
        (altered_output[..., 0, :] - altered_source[..., 0, :]).abs().max().item()
    )

    future = people.clone()
    future[:, 24:] = torch.randn(
        future[:, 24:].shape, generator=generator,
    ).to(device)
    future[:, 24:, ..., 2:4] = future[:, 24:, ..., 2:4].abs().clamp(0.02, 0.5)
    future_error = float((active[:, :24] - model(future, mask, camera)[:, :24]).abs().max().item())

    first = _candidate_model(_source_model()[0], DEBUG_SEED)
    torch.randn(1000)
    second = _candidate_model(_source_model()[0], DEBUG_SEED)
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    trainable = [name for name, parameter in first.named_parameters() if parameter.requires_grad]
    expected = ["occupancy_camera.weight"]
    if (
        epoch0_error > 1e-6
        or float(flux.abs().max().item()) <= 1e-5
        or stable_error > 1e-7
        or unready_error > 1e-7
        or permutation_flux_error > 1e-7
        or duplicate_error > 1e-7
        or active_exit_delta <= 1e-5
        or entry_error > 1e-6
        or zeroed_exit_error > 1e-6
        or altered_entry_error > 1e-6
        or future_error > 1e-6
        or not deterministic
        or trainable != expected
    ):
        raise RuntimeError(
            "occupancy-flux smoke failed "
            f"epoch0={epoch0_error} stable={stable_error} unready={unready_error} "
            f"perm={permutation_flux_error} duplicate={duplicate_error} "
            f"active={active_exit_delta} entry={entry_error} zeroed_exit={zeroed_exit_error} "
            f"altered_entry={altered_entry_error} "
            f"future={future_error} deterministic={deterministic} trainable={trainable}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "nonzero_random_flux_max_abs": float(flux.abs().max().item()),
        "stable_repeated_crowd_ready_flux_max_abs": stable_error,
        "unready_flux_max_abs": unready_error,
        "person_slot_permutation_flux_max_abs_error": permutation_flux_error,
        "exact_duplicate_geometry_occupancy_max_abs_error": duplicate_error,
        "active_exit_max_abs_delta": active_exit_delta,
        "entry_max_abs_error_vs_P065": entry_error,
        "zeroed_exit_input_perturbation_max_abs_error": zeroed_exit_error,
        "altered_input_entry_max_abs_error_vs_P065": altered_entry_error,
        "future_causality_max_abs_error": future_error,
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "trainable_parameter_names": trainable,
        "trainable_parameters": sum(p.numel() for p in first.parameters() if p.requires_grad),
        "geometry_indexes": [0, 1, 2, 3],
        "grid_size": GRID_SIZE,
        "lag_steps": LAG_STEPS,
        "thresholds": metadata["thresholds"],
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("occupancy-flux artifacts already exist")
    if not PROBE.is_file():
        raise FileNotFoundError(f"representation probe missing: {PROBE}")
    source, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_anonymous_occupancy_flux_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": "Can identity-free spatial occupancy change recover dense sequential exits without the FP/duplicate cost of learned anonymous set history?",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_safety_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "architecture": (
            "Freeze every P065 parameter. For each camera/timestep, rasterize active bbox geometry "
            "0..3 into a 4x4 per-cell max-overlap envelope. Subtract the envelope from exactly "
            "16 model steps earlier and project the signed 16-D delta through one shared zero-"
            "initialized 16->64 linear map before the frozen exit camera ReLU. Entry is exact P065."
        ),
        "churn_invariance": (
            "The added representation is permutation invariant and exact duplicate geometry is "
            "idempotent under max-envelope pooling. It never reads tracker IDs, route IDs, person "
            "identity, recognition identity, pose, confidence, association fields, or correspondence."
        ),
        "selection_contract": (
            "Epoch zero is eligible. Select the ten-epoch state only by the same strict settled-runtime "
            "validation key used for transient history. Independent dev is generated only if selected "
            "validation gains at least one sequential-exit TP with no precision/duplicate/wrong-direction regression."
        ),
        "decoder_contract": "Exact P065 thresholds and prominence; no calibration.",
        "representation_probe": {"path": str(PROBE.relative_to(ROOT)), "sha256": sha256_file(PROBE)},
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
        or frozen.get("representation_probe", {}).get("sha256") != sha256_file(PROBE)
    ):
        raise RuntimeError("occupancy-flux freeze binding changed")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("occupancy-flux fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("occupancy-flux selection requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="anonymous-occupancy-flux-v1"):
        _write_state("building_train")
        train = _build_examples("anonymous-occupancy-flux-v1-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        _write_state("building_validation", train_worlds=len(train))
        validation = _build_examples(
            "anonymous-occupancy-flux-v1-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"]
        )
        source, metadata, digest = _source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_patterns = _pattern_map("anonymous-occupancy-flux-v1-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        val_patterns = _pattern_map(
            "anonymous-occupancy-flux-v1-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"]
        )
        train_fit, stats = base._selective_training_examples(
            source, train, train_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        failed = []
        for gate_key, minimum in POPULATION_GATE.items():
            stat_key = gate_key.removeprefix("train_").removesuffix("_min")
            if int(stats[stat_key]) < int(minimum):
                failed.append(gate_key)
        if failed:
            raise RuntimeError(f"occupancy-flux population gate failed {failed}: {stats}")

        validation_baseline = base._eval_bundle(
            _source_model()[0].to(device), validation, val_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        _write_state(
            "training", train_worlds=len(train), validation_worlds=len(validation), adaptation_stats=stats
        )
        model = _candidate_model(_source_model()[0], int(PROTOCOL["model_seed"]))
        model, selected_epoch, selected_loss, history = training.train_model(
            train_fit,
            validation,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=float(PROTOCOL["source_preservation_weight"]),
            selection_key_fn=lambda candidate: base._selection_key(
                candidate, validation, val_patterns,
                thresholds=thresholds, prominence=prominence, device=device,
            ),
        )
        validation_candidate = base._eval_bundle(
            model, validation, val_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        selected_key = list(base._selection_key(
            model, validation, val_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        ))
        validation_gate = _validation_gate(validation_baseline, validation_candidate)
        if not validation_gate["pass"]:
            result = {
                "schema_version": 1,
                "kind": "passage_anonymous_occupancy_flux_v1_result",
                "date": "2026-11-06",
                "decision": "reject_before_independent_dev",
                "adaptation_stats": stats,
                "selected_epoch": int(selected_epoch),
                "selected_validation_loss": float(selected_loss),
                "selected_validation_runtime_key": selected_key,
                "validation_baseline": validation_baseline,
                "validation_candidate": validation_candidate,
                "validation_safety_gate": validation_gate,
                "train_history": history,
                "independent_dev_generated": False,
                "reviewed_real_used": False,
                "production_action": "none_P065_retained",
                "seed_disposition": "train/validation/model seeds consumed; independent-dev seed remains unused",
                "helper_sha256": sha256_file(Path(__file__)),
            }
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
            return result

        state = {"occupancy_camera.weight": model.occupancy_camera.weight.detach().cpu().clone()}
        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "anonymous_occupancy_flux_v1_selected_state",
            "source_p065_sha256": digest,
            "protocol": PROTOCOL,
            "selected_epoch": int(selected_epoch),
            "selected_validation_runtime_key": selected_key,
            "state_dict": state,
            "helper_sha256": sha256_file(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)
        _write_state(
            "building_independent_dev", selected_epoch=int(selected_epoch), selected_state_sha256=selected_sha
        )
        independent = _build_examples(
            "anonymous-occupancy-flux-v1-independent-dev",
            PROTOCOL["independent_dev_seed"], PROTOCOL["independent_dev"],
        )
        dev_patterns = _pattern_map(
            "anonymous-occupancy-flux-v1-independent-dev",
            PROTOCOL["independent_dev_seed"], PROTOCOL["independent_dev"],
        )
        baseline = base._eval_bundle(
            _source_model()[0].to(device), independent, dev_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        candidate = base._eval_bundle(
            model, independent, dev_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        acceptance = base._accept(baseline, candidate)
        if acceptance["pass"]:
            torch.save({
                "kind": "anonymous_occupancy_flux_v1_branch",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_state_sha256": selected_sha,
                "state_dict": state,
            }, BRANCH)
        result = {
            "schema_version": 1,
            "kind": "passage_anonymous_occupancy_flux_v1_result",
            "date": "2026-11-06",
            "decision": (
                "eligible_for_runtime_integration_and_fresh_synthetic_holdout"
                if acceptance["pass"] else "reject_before_runtime_integration"
            ),
            "adaptation_stats": stats,
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key,
            "validation_baseline": validation_baseline,
            "validation_candidate": validation_candidate,
            "validation_safety_gate": validation_gate,
            "train_history": history,
            "selected_state": {"path": str(SELECTED_STATE.relative_to(ROOT)), "sha256": selected_sha},
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "branch": (
                None if not acceptance["pass"]
                else {"path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)}
            ),
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        _write_json(RESULT, result)
        _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(json.dumps({
        "decision": result["decision"],
        "selected_epoch": result.get("selected_epoch"),
        "independent_dev_generated": "independent_dev_candidate" in result,
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
