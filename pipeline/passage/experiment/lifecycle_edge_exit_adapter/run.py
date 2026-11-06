"""Synthetic-only lifecycle-edge adapter for frozen P065 exits.

Fresh paired handoff-gap reconstruction proved a model-visible weakness: true
exits can keep an inside-loss -> outside-birth lifecycle sequence while P065's
exit score stays below threshold.  P065 already receives these anonymous local
lifecycle edges from the runtime feature stream but discards them.

This challenger freezes every P065 parameter and trains only one shared
zero-initialized 2->64 projection over per-camera birth/loss counts before the
frozen exit camera ReLU.  Entry remains exact P065.  No tracker ID value,
correspondence, ReID, threshold, prominence, or settlement rule is learned.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.history_step_delta_selective_preservation import run as selective
from pipeline.passage.experiment.subject_handoff_gap_confirmation import run as gap_confirmation
from pipeline.passage.experiment.subject_handoff_gap_reproduction import run as gap_base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
CONFIRMATION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "subject-handoff-gap-confirmation-v2-result-20261106.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-edge-exit-adapter-v1-freeze-20261106.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-edge-exit-adapter-v1-result-20261106.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-edge-exit-adapter-v1-run-state-20261106.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/"
    "lifecycle-edge-exit-adapter-v1-selected-20261106.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/"
    "lifecycle-edge-exit-adapter-v1-branch-20261106.pt"
)

DEBUG_SEED = 2026126590
REPRESENTATION_SEED = 2026126591
PROTOCOL = {
    "train_seed": 2026126501,
    "validation_seed": 2026126502,
    "independent_dev_seed": 2026126503,
    "model_seed": 2026126504,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 5e-4,
    "source_preservation_weight": 0.25,
    "training_device": "cuda",
    "handoff_gap_ms": [600.0, 1200.0],
    "source_fps": [15.0, 20.0, 30.0],
    "handoff_gap_source_fps": 30.0,
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {
        "scale": 0.005,
        "continuous_stream": 16,
        "dense_crowd": 80,
        "handoff_robustness": 8,
        "local_multiplicity": 64,
        "multi_crossing": 64,
        "tangential_edge_transfer": 8,
        "handoff_gap_pairs": 24,
    },
    "validation": {
        "scale": 0.0025,
        "continuous_stream": 8,
        "dense_crowd": 40,
        "handoff_robustness": 8,
        "local_multiplicity": 32,
        "multi_crossing": 32,
        "tangential_edge_transfer": 8,
        "handoff_gap_pairs": 8,
    },
    "independent_dev": {
        "scale": 0.005,
        "continuous_stream": 24,
        "dense_crowd": 96,
        "handoff_robustness": 16,
        "local_multiplicity": 64,
        "multi_crossing": 64,
        "tangential_edge_transfer": 16,
        "handoff_gap_pairs": 16,
    },
}

TARGET_FAMILIES = {
    "dense_crowd",
    "handoff_robustness",
    "local_multiplicity",
    "multi_crossing",
    "subject_handoff_gap",
}
VALIDATION_GATE = {
    "handoff_tp_gain_min": 2,
    "handoff_each_arm_tp_gain_min": 1,
    "handoff_fp_increase_max": 0,
    "handoff_duplicate_increase_max": 0,
    "handoff_wrong_direction_increase_max": 0,
    "broad_tp_regression_max": 0,
    "broad_fp_increase_max": 0,
    "broad_duplicate_increase_max": 0,
    "broad_wrong_direction_increase_max": 0,
    "broad_family_error_increase_max": 0,
}
ACCEPTANCE = {
    "handoff_tp_gain_min": 6,
    "handoff_each_arm_tp_gain_min": 2,
    "handoff_fp_increase_max": 0,
    "handoff_duplicate_increase_max": 0,
    "handoff_wrong_direction_increase_max": 0,
    "broad_tp_regression_max": 0,
    "broad_fp_increase_max": 0,
    "broad_duplicate_increase_max": 0,
    "broad_wrong_direction_increase_max": 0,
    "broad_family_error_increase_max": 0,
}
POPULATION_GATE = {
    "train_handoff_gap_misses_min": 10,
    "validation_handoff_gap_misses_min": 3,
    "dev_handoff_gap_misses_min": 6,
    "train_free_observable_exit_misses_min": 20,
    "train_handoff_positive_outside_birth_fraction_min": 0.95,
    "train_handoff_negative_outside_birth_worlds_max": 0,
}
SOURCE_PATHS = tuple(dict.fromkeys((*selective.SOURCE_PATHS, "pipeline/passage/scene_crossing.py")))
BROAD_FAMILIES = (
    "continuous_stream",
    "dense_crowd",
    "handoff_robustness",
    "local_multiplicity",
    "multi_crossing",
    "tangential_edge_transfer",
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_lifecycle_edge_exit_adapter_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("lifecycle-edge challenger requires directional P065")
    return model, metadata, digest


class LifecycleEdgeExitDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 plus shared anonymous birth/loss count injection on exit only."""

    def __init__(self) -> None:
        super().__init__()
        self.lifecycle_camera = nn.Linear(
            len(live.LIFECYCLE_EVENT_KINDS),
            live.CAMERA_EMBED_DIM,
            bias=False,
        )
        nn.init.zeros_(self.lifecycle_camera.weight)

    @staticmethod
    def _lifecycle_counts(
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        expected = live.LIFECYCLE_EVENT_DIM
        if lifecycle_events is None:
            return reference.new_zeros(
                (*reference.shape[:-3], len(live.CAMERA_ROLES), len(live.LIFECYCLE_EVENT_KINDS))
            )
        if lifecycle_events.shape[-1] != expected:
            raise ValueError(
                f"lifecycle edge dim changed: {lifecycle_events.shape[-1]} != {expected}"
            )
        shaped = lifecycle_events.reshape(
            *lifecycle_events.shape[:-1],
            len(live.CAMERA_ROLES),
            len(live.LIFECYCLE_EVENT_KINDS),
            live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
        )
        return shaped[..., 0]

    def _exit_hidden(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None,
    ) -> torch.Tensor:
        encoded = self.exit_expert.person(people)
        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=-2)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=-2).values
        maximum = torch.where(
            people_mask.any(dim=-1, keepdim=True),
            maximum,
            torch.zeros_like(maximum),
        )
        set_slots = self.exit_expert.person_set(encoded, people_mask).flatten(start_dim=-2)
        current = torch.cat((summed, mean, maximum, set_slots, camera_meta), dim=-1)
        lifecycle_counts = self._lifecycle_counts(lifecycle_events, people)
        camera = torch.relu(
            self.exit_expert.camera[0](current)
            + self.lifecycle_camera(lifecycle_counts)
        )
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
            self,
            people,
            entry_mask,
            camera_meta,
            lifecycle_events,
        )[..., 0, :]
        exit_hidden = self._exit_hidden(
            people,
            people_mask,
            camera_meta,
            lifecycle_events,
        )
        exit_logits = self.exit_expert.head(exit_hidden).reshape(
            *exit_hidden.shape[:-1],
            len(live.DIRECTIONS),
            len(live.EVENT_LANES),
        )[..., 1, :]
        return torch.stack((entry, exit_logits), dim=-2)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = LifecycleEdgeExitDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"lifecycle_camera.weight"}
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(
            f"unexpected P065->lifecycle-edge load: missing={loaded.missing_keys} "
            f"unexpected={loaded.unexpected_keys}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.lifecycle_camera.weight.requires_grad_(True)
    return model


def _trainable_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _counts(config: Mapping[str, Any]):
    counts = DEFAULT_COUNTS.scaled(float(config["scale"]))
    for name in BROAD_FAMILIES:
        value = int(config[name])
        counts = replace(counts, **{name: value})
    return counts


def _build_broad(split: str, seed: int, config: Mapping[str, Any]):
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
        dataset_workers=recommended_dataset_workers(),
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _broad_pattern_map(split: str, seed: int, config: Mapping[str, Any]):
    items = build_curriculum(
        split=split,
        counts=_counts(config),
        base_seed=int(seed),
    )
    return {
        str(item.world.world_id): str(getattr(item.world, "pattern", item.family))
        for item in items
    }


@contextmanager
def _gap_protocol(
    *, split: str, seed: int, pair_count: int
) -> Iterator[None]:
    original = gap_base.PROTOCOL
    configured = deepcopy(original)
    configured.update({
        "seed": int(seed),
        "split": str(split),
        "pair_count": int(pair_count),
        "total_gap_ms_arms": list(PROTOCOL["handoff_gap_ms"]),
        "source_fps": float(PROTOCOL["handoff_gap_source_fps"]),
    })
    gap_base.PROTOCOL = configured
    try:
        yield
    finally:
        gap_base.PROTOCOL = original


def _build_gap(split: str, seed: int, pair_count: int):
    with _gap_protocol(split=split, seed=seed, pair_count=pair_count):
        tagged = gap_base._build()
    examples = [row[4] for row in tagged]
    by_arm = {
        arm: [row[4] for row in tagged if str(row[0]) == arm]
        for arm in ("gap_600ms", "gap_1200ms")
    }
    pattern_by_world = {
        row[4].world_id: str(row[3].world.pattern)
        for row in tagged
    }
    return examples, pattern_by_world, by_arm


def _build_split(name: str, seed: int, config: Mapping[str, Any]):
    broad_split = f"lifecycle-edge-exit-adapter-v1-{name}-broad"
    gap_split = f"lifecycle-edge-exit-adapter-v1-{name}-handoff-gap"
    broad = _build_broad(broad_split, seed, config)
    broad_patterns = _broad_pattern_map(broad_split, seed, config)
    gap, gap_patterns, gap_by_arm = _build_gap(
        gap_split,
        seed,
        int(config["handoff_gap_pairs"]),
    )
    patterns = {**broad_patterns, **gap_patterns}
    return broad, gap, patterns, gap_by_arm


def _outside_birth_count(example: training.SceneCrossingExample) -> float:
    if example.lifecycle_events is None:
        return 0.0
    shaped = example.lifecycle_events.reshape(
        -1,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    outside = live.CAMERA_ROLES.index("outside")
    birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
    return float(shaped[:, outside, birth, 0].sum().item())


def _inside_loss_count(example: training.SceneCrossingExample) -> float:
    if example.lifecycle_events is None:
        return 0.0
    shaped = example.lifecycle_events.reshape(
        -1,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    inside = live.CAMERA_ROLES.index("inside")
    loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
    return float(shaped[:, inside, loss, 0].sum().item())


def _representation_smoke() -> dict[str, Any]:
    examples, _patterns, gap_by_arm = _build_gap(
        "lifecycle-edge-exit-adapter-v1-technical-representation",
        REPRESENTATION_SEED,
        4,
    )
    positives = [
        example
        for example in examples
        if any(
            truth.direction == "exit" and truth.key in example.observable_event_keys
            for truth in example.truth_events
        )
    ]
    negatives = [example for example in examples if not example.truth_events]
    positive_outside_birth = sum(_outside_birth_count(example) > 0.0 for example in positives)
    positive_inside_loss = sum(_inside_loss_count(example) > 0.0 for example in positives)
    negative_outside_birth = sum(_outside_birth_count(example) > 0.0 for example in negatives)
    negative_inside_loss = sum(_inside_loss_count(example) > 0.0 for example in negatives)
    arms = sorted(
        arm for arm, rows in gap_by_arm.items() if rows
    )
    if (
        arms != ["gap_1200ms", "gap_600ms"]
        or len(positives) != 8
        or len(negatives) != 8
        or positive_outside_birth != len(positives)
        or positive_inside_loss != len(positives)
        or negative_outside_birth != 0
        or negative_inside_loss != len(negatives)
    ):
        raise RuntimeError(
            "lifecycle representation smoke failed: "
            f"arms={arms} positives={len(positives)} negatives={len(negatives)} "
            f"positive_outside_birth={positive_outside_birth} "
            f"positive_inside_loss={positive_inside_loss} "
            f"negative_outside_birth={negative_outside_birth} "
            f"negative_inside_loss={negative_inside_loss}"
        )
    return {
        "seed": REPRESENTATION_SEED,
        "worlds": len(examples),
        "arms": arms,
        "positive_worlds": len(positives),
        "positive_with_inside_loss": positive_inside_loss,
        "positive_with_outside_birth": positive_outside_birth,
        "negative_worlds": len(negatives),
        "negative_with_inside_loss": negative_inside_loss,
        "negative_with_outside_birth": negative_outside_birth,
        "policy": "technical representation check only; seed is not reused for train/validation/dev",
    }


@torch.inference_mode()
def _selective_training_examples(
    source,
    examples: Sequence[training.SceneCrossingExample],
    pattern_by_world: Mapping[str, str],
    *,
    thresholds,
    prominence,
    device,
):
    logits_rows = training._logits_for_examples(source.to(device), examples, device=device)
    output = []
    stats = {
        "target_positive_worlds": 0,
        "target_negative_worlds": 0,
        "broad_preservation_only_worlds": 0,
        "free_observable_exit_misses": 0,
        "handoff_gap_free_observable_exit_misses": 0,
        "dense_free_observable_exit_misses": 0,
        "free_timesteps": 0,
        "handoff_positive_worlds": 0,
        "handoff_positive_outside_birth_worlds": 0,
        "handoff_negative_worlds": 0,
        "handoff_negative_outside_birth_worlds": 0,
    }
    exit_index = live.DIRECTIONS.index("exit")
    for example, logits in zip(examples, logits_rows, strict=True):
        if example.family == "subject_handoff_gap":
            has_truth = any(
                truth.direction == "exit" and truth.key in example.observable_event_keys
                for truth in example.truth_events
            )
            has_outside_birth = _outside_birth_count(example) > 0.0
            if has_truth:
                stats["handoff_positive_worlds"] += 1
                stats["handoff_positive_outside_birth_worlds"] += int(has_outside_birth)
            else:
                stats["handoff_negative_worlds"] += 1
                stats["handoff_negative_outside_birth_worlds"] += int(has_outside_birth)

        if example.family not in TARGET_FAMILIES:
            mode = torch.full(
                (len(example.timestamps_ms),),
                training.SOURCE_PRESERVATION_FULL,
                dtype=torch.uint8,
            )
            output.append(replace(
                example,
                event_supervision_mask=torch.zeros_like(example.event_supervision_mask),
                source_preservation_mode=mode,
            ))
            stats["broad_preservation_only_worlds"] += 1
            continue

        length = len(example.timestamps_ms)
        if not example.truth_events:
            stats["target_negative_worlds"] += 1
            mode = torch.full(
                (length,),
                training.SOURCE_PRESERVATION_NOINCREASE,
                dtype=torch.uint8,
            )
            output.append(replace(example, source_preservation_mode=mode))
            continue

        stats["target_positive_worlds"] += 1
        events = training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        _pairs, _matched_events, matched_truth = _match_events_to_truth(
            events,
            example.truth_events,
            event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        mode = torch.full(
            (length,),
            training.SOURCE_PRESERVATION_FULL,
            dtype=torch.uint8,
        )
        supervision = torch.zeros_like(example.event_supervision_mask)
        for truth_index, truth in enumerate(example.truth_events):
            if (
                truth_index in matched_truth
                or truth.direction != "exit"
                or truth.key not in example.observable_event_keys
            ):
                continue
            center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
            free = (
                (example.timestamps_ms - center).abs()
                <= float(training.EVENT_HEATMAP_RADIUS_MS) + 1e-9
            )
            if (
                not bool(free.any().item())
                or not bool((example.event_labels[free, exit_index, :] > 0).any().item())
            ):
                continue
            mode[free] = training.SOURCE_PRESERVATION_NONE
            supervision[free, exit_index, :] = example.event_supervision_mask[
                free, exit_index, :
            ]
            stats["free_observable_exit_misses"] += 1
            stats["handoff_gap_free_observable_exit_misses"] += int(
                example.family == "subject_handoff_gap"
            )
            stats["dense_free_observable_exit_misses"] += int(
                example.family == "dense_crowd"
            )
        stats["free_timesteps"] += int(
            (mode == training.SOURCE_PRESERVATION_NONE).sum().item()
        )
        output.append(replace(
            example,
            event_supervision_mask=supervision,
            source_preservation_mode=mode,
        ))
    return output, stats


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "confusion": dict(metrics["confusion"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "by_family": {
            family: dict(row)
            for family, row in (metrics.get("by_family") or {}).items()
        },
    }


def _evaluate(model, examples, *, thresholds, prominence, device):
    return _compact(training.evaluate(
        model,
        examples,
        thresholds=thresholds,
        peak_prominence=prominence,
        device=device,
    ))


def _eval_bundle(
    model,
    broad,
    gap,
    gap_by_arm,
    *,
    thresholds,
    prominence,
    device,
):
    by_arm = {}
    for arm in ("gap_600ms", "gap_1200ms"):
        rows = list(gap_by_arm.get(arm, ()))
        if not rows:
            raise RuntimeError(f"lifecycle-edge evaluation missing {arm}")
        by_arm[arm] = _evaluate(
            model,
            rows,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
    negatives = [example for example in gap if not example.truth_events]
    return {
        "broad": _evaluate(
            model,
            broad,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ),
        "handoff_gap": _evaluate(
            model,
            gap,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ),
        "handoff_gap_negatives": _evaluate(
            model,
            negatives,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ),
        "handoff_gap_by_arm": by_arm,
    }


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = (metrics.get("by_family") or {}).get(family) or {}
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _selection_key(
    model,
    broad,
    gap,
    gap_by_arm,
    *,
    thresholds,
    prominence,
    device,
):
    bundle = _eval_bundle(
        model,
        broad,
        gap,
        gap_by_arm,
        thresholds=thresholds,
        prominence=prominence,
        device=device,
    )
    broad_metrics = bundle["broad"]
    handoff = bundle["handoff_gap"]
    arm600 = bundle["handoff_gap_by_arm"]["gap_600ms"]
    arm1200 = bundle["handoff_gap_by_arm"]["gap_1200ms"]
    bc = broad_metrics["confusion"]
    hc = handoff["confusion"]
    return (
        float(hc["fp"]),
        float(handoff["duplicates"]),
        float(handoff["wrong_direction"]),
        float(bc["fp"]),
        float(broad_metrics["duplicates"]),
        float(broad_metrics["wrong_direction"]),
        -float(min(
            arm600["confusion"]["tp"],
            arm1200["confusion"]["tp"],
        )),
        -float(hc["tp"]),
        -float(bc["tp"]),
        float(bc["fp"] + bc["fn"]),
    )


def _gain(base: Mapping[str, Any], candidate: Mapping[str, Any], name: str) -> int:
    return int(candidate["confusion"][name]) - int(base["confusion"][name])


def _gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    bb = baseline["broad"]
    cb = candidate["broad"]
    bh = baseline["handoff_gap"]
    ch = candidate["handoff_gap"]
    checks = {
        "handoff_tp_gain": _gain(bh, ch, "tp") >= int(contract["handoff_tp_gain_min"]),
        "handoff_fp": _gain(bh, ch, "fp") <= int(contract["handoff_fp_increase_max"]),
        "handoff_duplicates": int(ch["duplicates"]) <= int(bh["duplicates"]) + int(contract["handoff_duplicate_increase_max"]),
        "handoff_wrong_direction": int(ch["wrong_direction"]) <= int(bh["wrong_direction"]) + int(contract["handoff_wrong_direction_increase_max"]),
        "broad_tp": _gain(bb, cb, "tp") >= -int(contract["broad_tp_regression_max"]),
        "broad_fp": _gain(bb, cb, "fp") <= int(contract["broad_fp_increase_max"]),
        "broad_duplicates": int(cb["duplicates"]) <= int(bb["duplicates"]) + int(contract["broad_duplicate_increase_max"]),
        "broad_wrong_direction": int(cb["wrong_direction"]) <= int(bb["wrong_direction"]) + int(contract["broad_wrong_direction_increase_max"]),
    }
    arm_gain = {}
    for arm in ("gap_600ms", "gap_1200ms"):
        gain = _gain(
            baseline["handoff_gap_by_arm"][arm],
            candidate["handoff_gap_by_arm"][arm],
            "tp",
        )
        arm_gain[arm] = gain
        checks[f"{arm}_tp_gain"] = gain >= int(
            contract["handoff_each_arm_tp_gain_min"]
        )
    family_error_delta = {}
    for family in BROAD_FAMILIES:
        delta = _family_error(cb, family) - _family_error(bb, family)
        family_error_delta[family] = delta
        checks[f"{family}_error"] = delta <= int(
            contract["broad_family_error_increase_max"]
        )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "handoff_tp_gain": _gain(bh, ch, "tp"),
        "handoff_arm_tp_gain": arm_gain,
        "broad_tp_gain": _gain(bb, cb, "tp"),
        "family_error_delta": family_error_delta,
    }


def _handoff_baseline_misses(bundle: Mapping[str, Any]) -> int:
    return int(bundle["handoff_gap"]["confusion"]["fn"])


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("lifecycle-edge smoke requires CUDA")
    device = torch.device("cuda")
    source, _metadata, _digest = _source_model()
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.randn(
        2,
        40,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        live.PERSON_DIM,
        generator=generator,
    ).to(device)
    mask = (
        torch.rand(
            2,
            40,
            len(live.CAMERA_ROLES),
            live.MAX_PEOPLE,
            generator=generator,
        )
        > 0.35
    ).to(device)
    camera = torch.randn(
        2,
        40,
        len(live.CAMERA_ROLES),
        live.CAMERA_META_DIM,
        generator=generator,
    ).to(device)
    lifecycle = torch.zeros(2, 40, live.LIFECYCLE_EVENT_DIM, device=device)
    shaped = lifecycle.reshape(
        2,
        40,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    shaped[:, 8, 0, 1, 0] = 0.125
    shaped[:, 15, 1, 0, 0] = 0.125

    baseline = source.to(device).eval()(people, mask, camera, lifecycle)
    initial = model(people, mask, camera, lifecycle)
    epoch0 = float((initial - baseline).abs().max().item())
    with torch.no_grad():
        model.lifecycle_camera.weight.normal_(0.0, 0.05)
    active = model(people, mask, camera, lifecycle)
    exit_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
    entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())
    zero_lifecycle = torch.zeros_like(lifecycle)
    zero_error = float(
        (
            model(people, mask, camera, zero_lifecycle)
            - source(people, mask, camera, zero_lifecycle)
        ).abs().max().item()
    )
    future = lifecycle.clone()
    future[:, 20:] = torch.randn(
        future[:, 20:].shape,
        generator=generator,
    ).to(device)
    future_error = float(
        (
            model(people, mask, camera, lifecycle)[:, :20]
            - model(people, mask, camera, future)[:, :20]
        ).abs().max().item()
    )
    first = _candidate_model(_source_model()[0], DEBUG_SEED)
    torch.randn(1000)
    second = _candidate_model(_source_model()[0], DEBUG_SEED)
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    trainable = [
        name for name, parameter in first.named_parameters() if parameter.requires_grad
    ]
    if (
        epoch0 > 1e-6
        or exit_delta <= 1e-5
        or entry_error > 1e-6
        or zero_error > 1e-6
        or future_error > 1e-6
        or not deterministic
        or trainable != ["lifecycle_camera.weight"]
    ):
        raise RuntimeError(
            "lifecycle-edge smoke failed "
            f"epoch0={epoch0} exit_delta={exit_delta} entry={entry_error} "
            f"zero={zero_error} future={future_error} deterministic={deterministic} "
            f"trainable={trainable}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0,
        "active_exit_max_abs_delta": exit_delta,
        "active_entry_max_abs_error_vs_P065": entry_error,
        "zero_lifecycle_max_abs_error_vs_P065": zero_error,
        "future_causality_max_abs_error": future_error,
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "trainable_parameter_names": trainable,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in first.parameters()
            if parameter.requires_grad
        ),
        "learned_lifecycle_features": ["birth_count", "loss_count"],
        "identity_values_used": False,
    }


def _confirmation_evidence() -> dict[str, Any]:
    if not CONFIRMATION.is_file():
        raise FileNotFoundError("lifecycle-edge challenger requires handoff-gap confirmation")
    result = json.loads(CONFIRMATION.read_text(encoding="utf-8"))
    if result.get("decision") != "mechanism_confirmed_authorize_focused_representation_challenger":
        raise RuntimeError("handoff-gap confirmation decision changed")
    if result.get("reviewed_real_used") is not False:
        raise RuntimeError("handoff-gap confirmation unexpectedly used reviewed real")
    if sorted(
        arm for arm, row in (result.get("arm_summary") or {}).items()
        if row.get("confirmation_pass")
    ) != ["gap_1200ms", "gap_600ms"]:
        raise RuntimeError("handoff-gap confirmation arms changed")
    return result


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("lifecycle-edge artifacts already exist")
    _confirmation_evidence()
    source, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_lifecycle_edge_exit_adapter_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can the already-produced anonymous per-camera birth/loss edge counts recover "
            "confirmed low-score handoff-gap exits while broad P065 behavior stays exact or improves?"
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "architecture": (
            "Freeze every P065 parameter. Reshape the existing lifecycle event tensor by "
            "camera and event kind, keep only normalized birth/loss counts, and pass each "
            "camera's two count impulses through one shared zero-initialized 2->64 bias-free "
            "linear projection added before the frozen P065 exit camera ReLU. The frozen joint, "
            "causal temporal stack, exit head, decoder and settlement then operate unchanged. "
            "Entry is exact P065."
        ),
        "identity_policy": (
            "The learned tensor contains only anonymous per-camera birth/loss counts. Tracker ID "
            "values, route identity, actor identity, recognition identity, ReID, lifecycle "
            "association cost/margin, and cross-camera correspondence are excluded."
        ),
        "supervision_contract": (
            "Only observable P065-missed exit heatmap windows in target synthetic families are "
            "free to change. Target negatives use no-increase preservation. Unrelated worlds are "
            "source-preservation-only. No real data, thresholds, loss weights, family weights, "
            "post-filters or settlement values are selected."
        ),
        "selection_contract": (
            "Epoch zero is eligible and bit-matches P065. Select validation lexicographically by "
            "handoff/broad FP, duplicates and wrong direction first, then balanced 600/1200 ms "
            "handoff TP, total handoff TP and broad TP. Independent dev is generated only if the "
            "frozen validation gate passes."
        ),
        "decoder_contract": "Exact P065 thresholds and peak prominence; no calibration.",
        "if_passes": (
            "Freeze the selected state and a fresh synthetic holdout before any reviewed-real replay."
        ),
        "if_fails": (
            "Reject without tuning this architecture, thresholds, loss, selected gaps, or consumed split."
        ),
        "source_p065": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "handoff_gap_confirmation": {
            "path": str(CONFIRMATION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(CONFIRMATION),
        },
        "gap_helper": {
            "path": str(Path(gap_base.__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(Path(gap_base.__file__).resolve()),
        },
        "owner_sources": _source_hashes(),
        "technical_smoke": _technical_smoke(),
        "representation_smoke": _representation_smoke(),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    _confirmation_evidence()
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("lifecycle-edge helper changed after freeze")
    if frozen.get("owner_sources") != _source_hashes():
        raise RuntimeError("Passage owner sources changed after lifecycle-edge freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after lifecycle-edge freeze")
    if frozen.get("handoff_gap_confirmation", {}).get("sha256") != sha256_file(CONFIRMATION):
        raise RuntimeError("handoff-gap confirmation changed after lifecycle-edge freeze")
    if frozen.get("gap_helper", {}).get("sha256") != sha256_file(Path(gap_base.__file__).resolve()):
        raise RuntimeError("handoff-gap helper changed after lifecycle-edge freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("lifecycle-edge fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("lifecycle-edge selection requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="lifecycle-edge-exit-adapter-v1"):
        _write_state("building_train")
        train_broad, train_gap, train_patterns, train_gap_by_arm = _build_split(
            "train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train"],
        )
        _write_state(
            "building_validation",
            train_broad_worlds=len(train_broad),
            train_gap_worlds=len(train_gap),
        )
        val_broad, val_gap, val_patterns, val_gap_by_arm = _build_split(
            "validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation"],
        )
        source, metadata, digest = _source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_all = [*train_broad, *train_gap]
        val_all = [*val_broad, *val_gap]
        train_fit, stats = _selective_training_examples(
            source,
            train_all,
            train_patterns,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        handoff_positive_fraction = (
            float(stats["handoff_positive_outside_birth_worlds"])
            / max(1, int(stats["handoff_positive_worlds"]))
        )
        if int(stats["handoff_gap_free_observable_exit_misses"]) < int(
            POPULATION_GATE["train_handoff_gap_misses_min"]
        ):
            raise RuntimeError(f"train handoff-gap miss gate failed: {stats}")
        if int(stats["free_observable_exit_misses"]) < int(
            POPULATION_GATE["train_free_observable_exit_misses_min"]
        ):
            raise RuntimeError(f"train free-exit miss gate failed: {stats}")
        if handoff_positive_fraction < float(
            POPULATION_GATE["train_handoff_positive_outside_birth_fraction_min"]
        ):
            raise RuntimeError(
                "train handoff positive outside-birth coverage failed: "
                f"fraction={handoff_positive_fraction} stats={stats}"
            )
        if int(stats["handoff_negative_outside_birth_worlds"]) > int(
            POPULATION_GATE["train_handoff_negative_outside_birth_worlds_max"]
        ):
            raise RuntimeError(f"train handoff negative outside-birth gate failed: {stats}")

        validation_baseline = _eval_bundle(
            _source_model()[0].to(device),
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        if _handoff_baseline_misses(validation_baseline) < int(
            POPULATION_GATE["validation_handoff_gap_misses_min"]
        ):
            raise RuntimeError(
                "validation handoff-gap baseline has insufficient misses: "
                f"{validation_baseline['handoff_gap']['confusion']}"
            )

        _write_state(
            "training",
            train_worlds=len(train_all),
            validation_worlds=len(val_all),
            adaptation_stats=stats,
        )
        model = _candidate_model(_source_model()[0], int(PROTOCOL["model_seed"]))
        model, selected_epoch, selected_loss, history = training.train_model(
            train_fit,
            val_all,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=float(PROTOCOL["source_preservation_weight"]),
            selection_key_fn=lambda candidate: _selection_key(
                candidate,
                val_broad,
                val_gap,
                val_gap_by_arm,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        validation_candidate = _eval_bundle(
            model,
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        selected_key = list(_selection_key(
            model,
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ))
        validation_gate = _gate(
            validation_baseline,
            validation_candidate,
            VALIDATION_GATE,
        )
        common = {
            "schema_version": 1,
            "kind": "passage_lifecycle_edge_exit_adapter_v1_result",
            "date": "2026-11-06",
            "adaptation_stats": stats,
            "train_handoff_positive_outside_birth_fraction": handoff_positive_fraction,
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key,
            "validation_baseline": validation_baseline,
            "validation_candidate": validation_candidate,
            "validation_gate": validation_gate,
            "train_history": history,
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        if not validation_gate["pass"]:
            result = {
                **common,
                "decision": "reject_before_independent_dev",
                "independent_dev_generated": False,
                "seed_disposition": (
                    "train/validation/model seeds consumed; independent-dev seed remains unused"
                ),
            }
            _write_json(RESULT, result)
            _write_state(
                "completed",
                decision=result["decision"],
                selected_epoch=int(selected_epoch),
            )
            return result

        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "lifecycle_camera.weight": model.lifecycle_camera.weight.detach().cpu().clone()
        }
        torch.save({
            "kind": "lifecycle_edge_exit_adapter_v1_selected_state",
            "source_p065_sha256": digest,
            "protocol": PROTOCOL,
            "selected_epoch": int(selected_epoch),
            "selected_validation_runtime_key": selected_key,
            "state_dict": state,
            "helper_sha256": sha256_file(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)

        _write_state(
            "building_independent_dev",
            selected_epoch=int(selected_epoch),
            selected_state_sha256=selected_sha,
        )
        dev_broad, dev_gap, dev_patterns, dev_gap_by_arm = _build_split(
            "independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
        )
        baseline = _eval_bundle(
            _source_model()[0].to(device),
            dev_broad,
            dev_gap,
            dev_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        if _handoff_baseline_misses(baseline) < int(
            POPULATION_GATE["dev_handoff_gap_misses_min"]
        ):
            raise RuntimeError(
                "independent dev handoff-gap baseline has insufficient misses: "
                f"{baseline['handoff_gap']['confusion']}"
            )
        candidate = _eval_bundle(
            model,
            dev_broad,
            dev_gap,
            dev_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        acceptance = _gate(baseline, candidate, ACCEPTANCE)
        if acceptance["pass"]:
            torch.save({
                "kind": "lifecycle_edge_exit_adapter_v1_branch",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_state_sha256": selected_sha,
                "state_dict": state,
            }, BRANCH)
        result = {
            **common,
            "decision": (
                "eligible_for_runtime_integration_and_fresh_synthetic_holdout"
                if acceptance["pass"]
                else "reject_before_runtime_integration"
            ),
            "selected_state": {
                "path": str(SELECTED_STATE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": selected_sha,
            },
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "branch": (
                None
                if not acceptance["pass"]
                else {
                    "path": str(BRANCH.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(BRANCH),
                }
            ),
            "seed_disposition": (
                "train/validation/independent-dev/model seeds consumed; do not reuse"
            ),
        }
        _write_json(RESULT, result)
        _write_state(
            "completed",
            decision=result["decision"],
            selected_epoch=int(selected_epoch),
        )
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
        "validation_gate": result.get("validation_gate"),
        "synthetic_acceptance": result.get("synthetic_acceptance"),
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
