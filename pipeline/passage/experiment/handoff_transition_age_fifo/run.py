"""Fresh-seed age-separated anonymous handoff transition challenger for frozen P065.

The timing audit showed that the fixed truth+700ms target frequently closes before
outside-birth evidence exists. This challenger keeps broad supervision unchanged,
uses causal-support-adaptive targets only on the synthetic handoff-gap shard, and
adds one consuming anonymous transition residual to frozen P065 exit logits. Pending
inside-loss batches keep independent ages in a bounded FIFO so later churn cannot
rejuvenate stale evidence.

No tracker-ID value, cross-camera correspondence, recognition identity, route
identity, or ReID enters the learned representation. Numeric local IDs are used
only upstream by the existing runtime to create anonymous lifecycle buckets.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import partial
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.lifecycle_edge_exit_adapter import run as base
from pipeline.passage.experiment.subject_handoff_gap_reproduction import run as gap_base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    recommended_dataset_workers,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
TIMING_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-lifecycle-timing-v1-result-20261106.json"
)
V1_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-residual-v1-result-20261106.json"
)
V2_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-geometry-v2-result-20261106.json"
)
AGE_REFRESH_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-age-refresh-v1-result-20261106.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-age-fifo-v1-freeze-20261106.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-age-fifo-v1-result-20261106.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-age-fifo-v1-run-state-20261106.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/handoff-transition-age-fifo-v1-selected-20261106.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/handoff-transition-age-fifo-v1-branch-20261106.pt"
)

DEBUG_SEED = 2026127390
PROTOCOL = deepcopy(base.PROTOCOL)
PROTOCOL.update({
    "train_seed": 2026127301,
    "validation_seed": 2026127302,
    "independent_dev_seed": 2026127303,
    "model_seed": 2026127304,
    "transition_max_age_ms": 3000.0,
    "transition_hidden_dim": 16,
    "broad_supervision_policy": training.SUPERVISION_PHYSICAL_TRUTH,
    "handoff_supervision_policy": training.SUPERVISION_CAUSAL_SUPPORT,
    "geometry_observed_span_normalizer_ms": 1500.0,
})
POPULATION_GATE = dict(base.POPULATION_GATE)
VALIDATION_GATE = dict(base.VALIDATION_GATE)
ACCEPTANCE = dict(base.ACCEPTANCE)
SOURCE_PATHS = tuple(dict.fromkeys((
    *base.SOURCE_PATHS,
    "pipeline/passage/experiment/lifecycle_edge_exit_adapter/run.py",
    "pipeline/passage/experiment/subject_handoff_gap_reproduction/run.py",
    "pipeline/passage/benchmark/receipts/handoff-lifecycle-timing-v1-result-20261106.json",
    "pipeline/passage/experiment/handoff_transition_residual/run.py",
    "pipeline/passage/benchmark/receipts/handoff-transition-residual-v1-result-20261106.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-geometry-v2-result-20261106.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-age-refresh-v1-result-20261106.json",
)))


GEOMETRY_FEATURE_NAMES = (
    *live.LIFECYCLE_EVENT_FEATURE_NAMES,
    "cx",
    "cy",
    "height",
    "observed_span_1500",
)
GEOMETRY_FEATURES_PER_BUCKET = len(GEOMETRY_FEATURE_NAMES)
GEOMETRY_LIFECYCLE_DIM = (
    len(live.CAMERA_ROLES)
    * len(live.LIFECYCLE_EVENT_KINDS)
    * GEOMETRY_FEATURES_PER_BUCKET
)


def _geometry_lifecycle(example: training.SceneCrossingExample) -> torch.Tensor:
    """Pack anonymous endpoint geometry without exposing camera-local ID values."""

    output = torch.zeros(
        (
            len(example.timestamps_ms),
            len(live.CAMERA_ROLES),
            len(live.LIFECYCLE_EVENT_KINDS),
            GEOMETRY_FEATURES_PER_BUCKET,
        ),
        dtype=torch.float32,
    )
    span_scale = float(PROTOCOL["geometry_observed_span_normalizer_ms"])
    for index, edges in enumerate(example.endpoint_edges):
        grouped: dict[tuple[int, int], list[Any]] = {}
        for edge in edges:
            role_index = live.CAMERA_ROLES.index(str(edge.camera_role))
            kind_index = live.LIFECYCLE_EVENT_KINDS.index(str(edge.kind))
            grouped.setdefault((role_index, kind_index), []).append(edge.snapshot)
        for (role_index, kind_index), snapshots in grouped.items():
            rows = []
            for snapshot in snapshots:
                normalized_vx = float(snapshot.vx_750) / max(float(snapshot.height), 0.05)
                rows.append((
                    float(snapshot.confidence),
                    math.tanh(float(snapshot.association_cost or 0.0)),
                    math.tanh(float(snapshot.association_margin or 0.0)),
                    math.tanh(normalized_vx),
                    math.tanh(float(snapshot.vh_750)),
                    max(-0.25, min(1.25, float(snapshot.cx))),
                    max(-0.25, min(1.25, float(snapshot.cy))),
                    max(0.0, min(1.5, float(snapshot.height))),
                    max(0.0, min(1.0, float(snapshot.observed_span_ms) / span_scale)),
                ))
            output[index, role_index, kind_index, 0] = min(
                1.0, len(rows) / float(live.MAX_PEOPLE)
            )
            output[index, role_index, kind_index, 1:] = torch.tensor(
                rows, dtype=torch.float32
            ).mean(dim=0)
    return output.flatten(start_dim=1)


def _with_geometry(example: training.SceneCrossingExample) -> training.SceneCrossingExample:
    return replace(example, lifecycle_events=_geometry_lifecycle(example))


def _outside_birth_count(example: training.SceneCrossingExample) -> float:
    if example.lifecycle_events is None:
        return 0.0
    shaped = example.lifecycle_events.reshape(
        -1,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        GEOMETRY_FEATURES_PER_BUCKET,
    )
    outside = live.CAMERA_ROLES.index("outside")
    birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
    return float(shaped[:, outside, birth, 0].sum().item())


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_handoff_transition_age_fifo_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("handoff transition residual requires directional P065")
    return model, metadata, digest


class HandoffAgeFifoTransitionResidualDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 plus a bounded age-separated anonymous handoff pulse."""

    TRANSITION_DIM = 20

    def __init__(self) -> None:
        super().__init__()
        hidden = int(PROTOCOL["transition_hidden_dim"])
        self.transition_input = nn.Linear(self.TRANSITION_DIM + len(live.EVENT_LANES), hidden, bias=False)
        self.transition_head = nn.Linear(hidden, len(live.EVENT_LANES), bias=False)
        nn.init.zeros_(self.transition_head.weight)

    @staticmethod
    def _lifecycle(lifecycle_events: torch.Tensor | None, reference: torch.Tensor) -> torch.Tensor:
        if lifecycle_events is None:
            return reference.new_zeros((*reference.shape[:2], GEOMETRY_LIFECYCLE_DIM))
        if lifecycle_events.shape[-1] != GEOMETRY_LIFECYCLE_DIM:
            raise ValueError(
                f"geometry lifecycle dim changed: {lifecycle_events.shape[-1]} != {GEOMETRY_LIFECYCLE_DIM}"
            )
        return lifecycle_events

    def _transition_features(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        lifecycle = self._lifecycle(lifecycle_events, reference)
        shaped = lifecycle.reshape(
            *lifecycle.shape[:-1],
            len(live.CAMERA_ROLES),
            len(live.LIFECYCLE_EVENT_KINDS),
            GEOMETRY_FEATURES_PER_BUCKET,
        )
        inside = live.CAMERA_ROLES.index("inside")
        outside = live.CAMERA_ROLES.index("outside")
        birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
        loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
        inside_loss = shaped[..., inside, loss, :]
        outside_birth = shaped[..., outside, birth, :]
        batch, steps = inside_loss.shape[:2]
        output: list[torch.Tensor] = []
        max_age_ms = float(PROTOCOL["transition_max_age_ms"])
        sample_ms = float(live.SAMPLE_PERIOD_MS)
        queue_steps = int(math.floor(max_age_ms / sample_ms + 1e-9)) + 1
        descriptor_dim = GEOMETRY_FEATURES_PER_BUCKET - 1
        pending_count = lifecycle.new_zeros(batch, queue_steps)
        pending_desc = lifecycle.new_zeros(batch, queue_steps, descriptor_dim)
        age = (
            torch.arange(queue_steps, device=lifecycle.device, dtype=lifecycle.dtype)
            * sample_ms
            / max_age_ms
        ).clamp(0.0, 1.0)

        def oldest_first_amount(counts: torch.Tensor, amount: torch.Tensor) -> torch.Tensor:
            oldest = counts.flip(dims=(1,))
            before = oldest.cumsum(dim=1) - oldest
            take = torch.minimum(
                oldest,
                (amount[:, None] - before).clamp(min=0.0),
            )
            return take.flip(dims=(1,))

        for index in range(steps):
            # Advancing the fixed queue makes expiry independent for every loss batch.
            # Slot N always means N * SAMPLE_PERIOD_MS old; the last slot is exactly
            # transition_max_age_ms and falls out on the next tick.
            pending_count = torch.cat(
                (pending_count.new_zeros(batch, 1), pending_count[:, :-1]), dim=1
            )
            pending_desc = torch.cat(
                (
                    pending_desc.new_zeros(batch, 1, descriptor_dim),
                    pending_desc[:, :-1],
                ),
                dim=1,
            )

            current_loss = inside_loss[:, index]
            loss_count = current_loss[:, 0].clamp(min=0.0)
            pending_count[:, 0] = loss_count
            pending_desc[:, 0] = current_loss[:, 1:]

            # Match V2's normalized-capacity ceiling without rejuvenating old state.
            # When churn exceeds the ceiling, discard oldest unmatched capacity first
            # so fresh evidence cannot extend stale evidence's lifetime.
            overflow = (pending_count.sum(dim=1) - 1.0).clamp(min=0.0)
            dropped = oldest_first_amount(pending_count, overflow)
            pending_count = (pending_count - dropped).clamp(min=0.0)
            pending_desc = torch.where(
                (pending_count > 1e-9)[..., None],
                pending_desc,
                torch.zeros_like(pending_desc),
            )

            current_birth = outside_birth[:, index]
            birth_count = current_birth[:, 0].clamp(min=0.0)
            consumed = oldest_first_amount(pending_count, birth_count)
            matched_count = consumed.sum(dim=1)
            gate = matched_count > 1e-9
            safe = matched_count.clamp(min=1e-9)
            source_desc = (
                pending_desc * consumed[..., None]
            ).sum(dim=1) / safe[:, None]
            matched_age = (consumed * age[None, :]).sum(dim=1) / safe
            token = torch.cat((
                matched_count[:, None],
                source_desc,
                current_birth[:, 1:],
                matched_age[:, None],
            ), dim=-1)
            token = token * gate[:, None].to(token.dtype)
            output.append(token)

            pending_count = (pending_count - consumed).clamp(min=0.0)
            pending_desc = torch.where(
                (pending_count > 1e-9)[..., None],
                pending_desc,
                torch.zeros_like(pending_desc),
            )
        return torch.stack(output, dim=1)

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base_logits = live.SceneCrossingDirectionalModel.forward(
            self, people, people_mask, camera_meta, lifecycle_events
        )
        transition = self._transition_features(lifecycle_events, people)
        gate = (transition[..., :1].abs() > 1e-9).to(base_logits.dtype)
        source_exit = base_logits[..., 1, :]
        features = torch.cat((transition, source_exit * gate), dim=-1)
        delta = self.transition_head(torch.relu(self.transition_input(features)))
        return torch.stack((base_logits[..., 0, :], source_exit + delta), dim=-2)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = HandoffAgeFifoTransitionResidualDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"transition_input.weight", "transition_head.weight"}
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(
            f"unexpected P065->transition load: missing={loaded.missing_keys} unexpected={loaded.unexpected_keys}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.transition_input.weight.requires_grad_(True)
    model.transition_head.weight.requires_grad_(True)
    return model


def _trainable_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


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
        supervision_policy=str(PROTOCOL["broad_supervision_policy"]),
    )


@contextmanager
def _gap_protocol(*, split: str, seed: int, pair_count: int) -> Iterator[None]:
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
        tagged = gap_base._tagged_items()
    fn = partial(
        training._example_for_item,
        supervision_policy=str(PROTOCOL["handoff_supervision_policy"]),
        retain_retired_tracklets=False,
    )
    items = [item for _arm, _pair, _role, item in tagged]
    workers = recommended_dataset_workers()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as executor:
            examples = list(executor.map(fn, items, chunksize=1))
    else:
        examples = list(map(fn, items))
    rows = [
        (tagged[index][0], tagged[index][1], tagged[index][2], tagged[index][3], examples[index])
        for index in range(len(tagged))
    ]
    by_arm = {
        arm: [row[4] for row in rows if str(row[0]) == arm]
        for arm in ("gap_600ms", "gap_1200ms")
    }
    patterns = {row[4].world_id: str(row[3].world.pattern) for row in rows}
    return examples, patterns, by_arm


def _build_split(name: str, seed: int, config: Mapping[str, Any]):
    broad_split = f"handoff-transition-age-fifo-v1-{name}-broad"
    gap_split = f"handoff-transition-age-fifo-v1-{name}-handoff-gap"
    broad_raw = _build_broad(broad_split, seed, config)
    broad_patterns = base._broad_pattern_map(broad_split, seed, config)
    gap_raw, gap_patterns, gap_by_arm_raw = _build_gap(
        gap_split, seed, int(config["handoff_gap_pairs"])
    )
    broad = [_with_geometry(example) for example in broad_raw]
    gap = [_with_geometry(example) for example in gap_raw]
    gap_by_world = {example.world_id: example for example in gap}
    gap_by_arm = {
        arm: [gap_by_world[example.world_id] for example in examples]
        for arm, examples in gap_by_arm_raw.items()
    }
    return broad, gap, {**broad_patterns, **gap_patterns}, gap_by_arm


def _selective_training_examples(
    source,
    examples: Sequence[training.SceneCrossingExample],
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
        "handoff_adaptive_free_timesteps": 0,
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
            has_birth = _outside_birth_count(example) > 0.0
            if has_truth:
                stats["handoff_positive_worlds"] += 1
                stats["handoff_positive_outside_birth_worlds"] += int(has_birth)
            else:
                stats["handoff_negative_worlds"] += 1
                stats["handoff_negative_outside_birth_worlds"] += int(has_birth)

        if example.family not in base.TARGET_FAMILIES:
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
                (length,), training.SOURCE_PRESERVATION_NOINCREASE, dtype=torch.uint8
            )
            output.append(replace(example, source_preservation_mode=mode))
            continue

        stats["target_positive_worlds"] += 1
        events = training._events_for_logits(
            example, logits, thresholds=thresholds, peak_prominence=prominence
        )
        _pairs, _matched_events, matched_truth = _match_events_to_truth(
            events,
            example.truth_events,
            event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        mode = torch.full(
            (length,), training.SOURCE_PRESERVATION_FULL, dtype=torch.uint8
        )
        supervision = torch.zeros_like(example.event_supervision_mask)
        for truth_index, truth in enumerate(example.truth_events):
            if (
                truth_index in matched_truth
                or truth.direction != "exit"
                or truth.key not in example.observable_event_keys
            ):
                continue
            if example.family == "subject_handoff_gap":
                free = (example.event_labels[:, exit_index, :] > 0.0).any(dim=-1)
            else:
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
            is_handoff = example.family == "subject_handoff_gap"
            stats["handoff_gap_free_observable_exit_misses"] += int(is_handoff)
            stats["dense_free_observable_exit_misses"] += int(
                example.family == "dense_crowd"
            )
            if is_handoff:
                stats["handoff_adaptive_free_timesteps"] += int(free.sum().item())
        stats["free_timesteps"] += int(
            (mode == training.SOURCE_PRESERVATION_NONE).sum().item()
        )
        output.append(replace(
            example,
            event_supervision_mask=supervision,
            source_preservation_mode=mode,
        ))
    return output, stats


def _geometry_identity_smoke() -> dict[str, Any]:
    snapshot = SimpleNamespace(
        confidence=0.88,
        association_cost=0.17,
        association_margin=0.42,
        vx_750=-0.15,
        vh_750=0.09,
        cx=0.21,
        cy=0.73,
        height=0.34,
        observed_span_ms=900.0,
    )
    edges = (
        SimpleNamespace(
            kind="loss", camera_role="inside", local_track_id=7, snapshot=snapshot
        ),
        SimpleNamespace(
            kind="birth", camera_role="outside", local_track_id=11, snapshot=snapshot
        ),
    )
    changed_ids = tuple(
        SimpleNamespace(
            kind=edge.kind,
            camera_role=edge.camera_role,
            local_track_id=edge.local_track_id + 9000,
            snapshot=edge.snapshot,
        )
        for edge in edges
    )
    base = SimpleNamespace(
        timestamps_ms=torch.tensor([50.0], dtype=torch.float32),
        endpoint_edges=(edges,),
    )
    changed = SimpleNamespace(
        timestamps_ms=base.timestamps_ms,
        endpoint_edges=(changed_ids,),
    )
    packed = _geometry_lifecycle(base)
    changed_packed = _geometry_lifecycle(changed)
    identity_error = float((packed - changed_packed).abs().max().item())
    if identity_error > 0.0:
        raise RuntimeError(
            f"geometry lifecycle depends on camera-local ID values: {identity_error}"
        )
    return {
        "camera_local_id_value_invariance_max_abs_error": identity_error,
        "geometry_lifecycle_dim": GEOMETRY_LIFECYCLE_DIM,
    }


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    device = torch.device("cpu")
    source, _metadata, _digest = _source_model()
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.randn(
        2, 80, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM,
        generator=generator,
    ).to(device)
    mask = (
        torch.rand(
            2, 80, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator
        ) > 0.35
    ).to(device)
    camera = torch.randn(
        2, 80, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator
    ).to(device)
    lifecycle = torch.zeros(2, 80, GEOMETRY_LIFECYCLE_DIM, device=device)
    shaped = lifecycle.reshape(
        2, 80,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        GEOMETRY_FEATURES_PER_BUCKET,
    )
    inside = live.CAMERA_ROLES.index("inside")
    outside = live.CAMERA_ROLES.index("outside")
    birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
    loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
    shaped[:, 8, inside, loss] = torch.tensor(
        [0.125, 0.82, 0.20, 0.34, -0.40, -0.18, 0.18, 0.72, 0.31, 0.60],
        device=device,
    )
    shaped[:, 22, outside, birth] = torch.tensor(
        [0.125, 0.91, 0.14, 0.48, 0.32, 0.21, 0.83, 0.68, 0.28, 0.42],
        device=device,
    )
    shaped[:, 23, outside, birth] = torch.tensor(
        [0.125, 0.75, 0.22, 0.31, 0.18, 0.11, 0.74, 0.64, 0.25, 0.30],
        device=device,
    )

    source = source.to(device).eval()
    baseline = source(people, mask, camera, lifecycle)
    initial = model(people, mask, camera, lifecycle)
    epoch0 = float((initial - baseline).abs().max().item())
    tokens = model._transition_features(lifecycle, people)
    active_steps = (tokens[..., 0] > 1e-9).sum(dim=1)
    consuming_ok = bool(torch.equal(active_steps.cpu(), torch.ones_like(active_steps).cpu()))
    first_active = [
        int((tokens[row, :, 0] > 1e-9).nonzero(as_tuple=False)[0].item())
        for row in range(tokens.shape[0])
    ]

    geometry_variant = lifecycle.clone()
    geometry_shaped = geometry_variant.reshape_as(shaped)
    geometry_shaped[:, 22, outside, birth, 6] += 0.17
    geometry_token_delta = float(
        (model._transition_features(geometry_variant, people) - tokens).abs().max().item()
    )

    with torch.no_grad():
        model.transition_head.weight.normal_(0.0, 0.08)
    active = model(people, mask, camera, lifecycle)
    exit_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
    entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())

    zero = torch.zeros_like(lifecycle)
    zero_error = float(
        (model(people, mask, camera, zero) - source(people, mask, camera, zero))
        .abs().max().item()
    )
    future = lifecycle.clone()
    future[:, 40:] = torch.randn(
        future[:, 40:].shape, generator=generator, device=device
    )
    future_error = float(
        (model(people, mask, camera, lifecycle)[:, :40]
         - model(people, mask, camera, future)[:, :40]).abs().max().item()
    )

    outside_only = torch.zeros_like(lifecycle)
    outside_shaped = outside_only.reshape_as(shaped)
    outside_shaped[:, 22, outside, birth] = shaped[:, 22, outside, birth]
    outside_only_active = int(
        (model._transition_features(outside_only, people)[..., 0] > 1e-9).sum().item()
    )

    expired = torch.zeros_like(lifecycle)
    expired_shaped = expired.reshape_as(shaped)
    expired_shaped[:, 0, inside, loss] = shaped[:, 8, inside, loss]
    expired_shaped[:, 70, outside, birth] = shaped[:, 22, outside, birth]
    expired_active = int(
        (model._transition_features(expired, people)[..., 0] > 1e-9).sum().item()
    )

    refresh_steps = 176
    refresh = torch.zeros(1, refresh_steps, GEOMETRY_LIFECYCLE_DIM, device=device)
    refresh_shaped = refresh.reshape(
        1,
        refresh_steps,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        GEOMETRY_FEATURES_PER_BUCKET,
    )
    one_person = 1.0 / float(live.MAX_PEOPLE)
    for step in (0, 56, 112, 168):
        refresh_shaped[0, step, inside, loss, 0] = one_person
    refresh_shaped[0, 174, outside, birth, 0] = 4.0 * one_person
    refresh_tokens = model._transition_features(
        refresh, torch.zeros(1, refresh_steps, 1, device=device)
    )
    refresh_matched = float(refresh_tokens[0, 174, 0].item())

    fifo = torch.zeros(1, 32, GEOMETRY_LIFECYCLE_DIM, device=device)
    fifo_shaped = fifo.reshape(
        1,
        32,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        GEOMETRY_FEATURES_PER_BUCKET,
    )
    cx_index = GEOMETRY_FEATURE_NAMES.index("cx")
    fifo_shaped[0, 8, inside, loss, 0] = one_person
    fifo_shaped[0, 8, inside, loss, cx_index] = 0.2
    fifo_shaped[0, 12, inside, loss, 0] = one_person
    fifo_shaped[0, 12, inside, loss, cx_index] = 0.8
    fifo_shaped[0, 14, outside, birth, 0] = one_person
    fifo_shaped[0, 15, outside, birth, 0] = one_person
    fifo_tokens = model._transition_features(
        fifo, torch.zeros(1, 32, 1, device=device)
    )
    fifo_first_source_cx = float(fifo_tokens[0, 14, cx_index].item())
    fifo_second_source_cx = float(fifo_tokens[0, 15, cx_index].item())

    first = _candidate_model(_source_model()[0], DEBUG_SEED)
    torch.randn(1000)
    second = _candidate_model(_source_model()[0], DEBUG_SEED)
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    trainable = [
        name for name, parameter in first.named_parameters() if parameter.requires_grad
    ]
    expected_names = ["transition_input.weight", "transition_head.weight"]
    if (
        epoch0 > 1e-6
        or exit_delta <= 1e-5
        or entry_error > 1e-6
        or zero_error > 1e-6
        or future_error > 1e-6
        or geometry_token_delta <= 1e-5
        or not consuming_ok
        or first_active != [22, 22]
        or outside_only_active != 0
        or expired_active != 0
        or abs(refresh_matched - one_person) > 1e-6
        or abs(fifo_first_source_cx - 0.2) > 1e-6
        or abs(fifo_second_source_cx - 0.8) > 1e-6
        or not deterministic
        or trainable != expected_names
    ):
        raise RuntimeError(
            "handoff geometry transition smoke failed "
            f"epoch0={epoch0} exit={exit_delta} entry={entry_error} zero={zero_error} "
            f"future={future_error} geometry={geometry_token_delta} "
            f"consuming={consuming_ok} first={first_active} "
            f"outside_only={outside_only_active} expired={expired_active} "
            f"refresh={refresh_matched} fifo=({fifo_first_source_cx},{fifo_second_source_cx}) "
            f"deterministic={deterministic} trainable={trainable}"
        )
    return {
        **_geometry_identity_smoke(),
        "smoke_device": str(device),
        "epoch0_max_abs_error_vs_P065": epoch0,
        "active_exit_max_abs_delta": exit_delta,
        "active_entry_max_abs_error_vs_P065": entry_error,
        "zero_lifecycle_max_abs_error_vs_P065_after_activation": zero_error,
        "future_causality_max_abs_error": future_error,
        "geometry_only_transition_token_max_abs_delta": geometry_token_delta,
        "one_source_loss_emits_one_transition": consuming_ok,
        "transition_first_active_steps": first_active,
        "outside_birth_without_inside_loss_transitions": outside_only_active,
        "expired_inside_loss_transitions": expired_active,
        "stale_refresh_matched_count": refresh_matched,
        "stale_refresh_expected_matched_count": one_person,
        "fifo_first_source_cx": fifo_first_source_cx,
        "fifo_second_source_cx": fifo_second_source_cx,
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "trainable_parameter_names": trainable,
        "trainable_parameters": sum(
            parameter.numel() for parameter in first.parameters() if parameter.requires_grad
        ),
        "transition_feature_names": [
            "matched_count",
            *[f"source_{name}" for name in GEOMETRY_FEATURE_NAMES[1:]],
            *[f"destination_{name}" for name in GEOMETRY_FEATURE_NAMES[1:]],
            "normalized_age",
        ],
        "transition_max_age_ms": float(PROTOCOL["transition_max_age_ms"]),
        "identity_values_used": False,
    }


def _timing_evidence() -> dict[str, Any]:
    timing = json.loads(TIMING_RESULT.read_text(encoding="utf-8"))
    if timing.get("decision") != "causal_supervision_misalignment_confirmed":
        raise RuntimeError("handoff timing decision changed")
    if int((timing.get("overall") or {}).get("P065_misses_after_fixed_free_window", -1)) != 20:
        raise RuntimeError("handoff timing late-miss evidence changed")
    if timing.get("reviewed_real_used") is not False:
        raise RuntimeError("handoff timing unexpectedly used reviewed real")
    return timing


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _v1_evidence() -> dict[str, Any]:
    result = json.loads(V1_RESULT.read_text(encoding="utf-8"))
    if result.get("decision") != "reject_before_independent_dev":
        raise RuntimeError("V1 transition decision changed")
    if int(result.get("selected_epoch", -1)) != 3:
        raise RuntimeError("V1 selected epoch changed")
    history = {int(row["epoch"]): row for row in result.get("train_history", [])}
    epoch9 = history.get(9)
    if epoch9 is None or list(epoch9.get("selection_key") or []) != [
        0.0, 0.0, 0.0, 24.0, 10.0, 8.0, -6.0, -13.0, -185.0, 63.0
    ]:
        raise RuntimeError("V1 late handoff/safety evidence changed")
    if result.get("reviewed_real_used") is not False:
        raise RuntimeError("V1 unexpectedly used reviewed real")
    return {
        "path": str(V1_RESULT.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256_file(V1_RESULT),
        "selected_epoch": 3,
        "selected_handoff_tp_gain": int(result["validation_gate"]["handoff_tp_gain"]),
        "epoch9_selection_key": list(epoch9["selection_key"]),
        "interpretation": (
            "late one-shot states recovered handoff and broad truths but first added one broad FP "
            "and one duplicate; add endpoint geometry without changing the consumed protocol"
        ),
    }


def _v2_rejection_evidence() -> dict[str, Any]:
    result = json.loads(V2_RESULT.read_text(encoding="utf-8"))
    refresh = json.loads(AGE_REFRESH_RESULT.read_text(encoding="utf-8"))
    if result.get("decision") != "reject_invariant_violation_before_epoch1":
        raise RuntimeError("geometry V2 rejection decision changed")
    if result.get("reviewed_real_used") is not False:
        raise RuntimeError("geometry V2 unexpectedly used reviewed real")
    if refresh.get("decision") != "age_refresh_can_rejuvenate_expired_anonymous_capacity":
        raise RuntimeError("age-refresh evidence changed")
    extended = refresh.get("extended_renewal_probe") or {}
    if float(extended.get("matched_count", -1.0)) != 0.5:
        raise RuntimeError("extended stale-refresh evidence changed")
    return {
        "v2_result": str(V2_RESULT.relative_to(ROOT)).replace("\\", "/"),
        "v2_result_sha256": sha256_file(V2_RESULT),
        "age_refresh_result": str(AGE_REFRESH_RESULT.relative_to(ROOT)).replace("\\", "/"),
        "age_refresh_result_sha256": sha256_file(AGE_REFRESH_RESULT),
        "extended_renewal_probe": extended,
        "interpretation": (
            "The pooled transition state violated its 3000 ms horizon because newer losses "
            "reset one shared age. Preserve each anonymous loss batch's age independently."
        ),
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("handoff transition fresh artifacts already exist")
    timing = _timing_evidence()
    v1_evidence = _v1_evidence()
    v2_evidence = _v2_rejection_evidence()
    _source, metadata, digest = _source_model()
    smoke = _technical_smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_transition_age_fifo_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can independently aging anonymous inside-loss batches preserve the useful "
            "one-shot handoff signal while preventing stale renewal, broad false events "
            "and duplicate re-arming?"
        ),
        "architecture": (
            "Freeze P065. Keep anonymous inside-loss batches in a 61-slot FIFO covering "
            "0..3000 ms at the 50 ms model clock. Each batch keeps its own endpoint descriptor "
            "and age; advancing time expires it independently. Pending normalized capacity is "
            "capped at 1.0 by dropping oldest overflow. At an outside-birth tick consume "
            "eligible capacity once, oldest-first, and form the same 20D token from matched "
            "count; weighted consumed source confidence, association quality, motion, cx, cy, "
            "height and observed span; destination descriptors; plus weighted normalized age. "
            "Concatenate gated frozen P065 exit logits, apply the same 22->16->2 bias-free "
            "residual, and zero-initialize the final layer. Entry is exact P065."
        ),
        "supervision_contract": (
            "Broad synthetic examples keep physical-truth fixed-delay supervision. Only the "
            "subject-handoff-gap shard uses the existing causal cross-camera support-adaptive "
            "target. Source preservation is freed only around a P065-missed observable truth's "
            "actual label heatmap; all other positive timesteps preserve P065, and negatives "
            "remain no-increase constrained."
        ),
        "protocol": PROTOCOL,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "v1_transition_evidence": v1_evidence,
        "v2_rejection_evidence": v2_evidence,
        "timing_evidence": {
            "path": str(TIMING_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(TIMING_RESULT),
            "overall": timing["overall"],
        },
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"), "sha256": digest},
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "source_hashes": _source_hashes(),
        "technical_smoke": smoke,
        "identity_policy": (
            "Numeric camera-local tracker IDs may route upstream lifecycle bookkeeping but "
            "their values are never learned, compared across cameras, or exposed to this model."
        ),
        "if_validation_fails": (
            "Reject before independent dev. Do not retune the consumed split, FIFO policy, "
            "geometry fields, transition age, labels, thresholds, family weights or architecture."
        ),
        "if_validation_passes": (
            "Freeze exact selected state before generating untouched independent dev. If dev "
            "passes, separately freeze a fresh synthetic holdout before reviewed-real replay."
        ),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("handoff transition helper changed after freeze")
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("handoff transition protocol changed after freeze")
    if frozen["source_hashes"] != _source_hashes():
        raise RuntimeError("handoff transition source binding changed after freeze")
    if frozen["timing_evidence"]["sha256"] != sha256_file(TIMING_RESULT):
        raise RuntimeError("handoff timing evidence changed after transition freeze")
    if frozen["v1_transition_evidence"]["sha256"] != sha256_file(V1_RESULT):
        raise RuntimeError("V1 transition evidence changed after FIFO freeze")
    v2 = frozen.get("v2_rejection_evidence") or {}
    if v2.get("v2_result_sha256") != sha256_file(V2_RESULT):
        raise RuntimeError("V2 rejection evidence changed after FIFO freeze")
    if v2.get("age_refresh_result_sha256") != sha256_file(AGE_REFRESH_RESULT):
        raise RuntimeError("age-refresh evidence changed after FIFO freeze")
    _model, _metadata, digest = _source_model()
    if frozen["source_p065"]["sha256"] != digest:
        raise RuntimeError("P065 changed after handoff transition freeze")
    return frozen


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("handoff transition fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("handoff transition selection requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="handoff-transition-age-fifo-v1"):
        _write_state("building_train")
        train_broad, train_gap, _train_patterns, train_gap_by_arm = _build_split(
            "train", int(PROTOCOL["train_seed"]), PROTOCOL["train"]
        )
        _write_state(
            "building_validation",
            train_broad_worlds=len(train_broad),
            train_gap_worlds=len(train_gap),
        )
        val_broad, val_gap, _val_patterns, val_gap_by_arm = _build_split(
            "validation", int(PROTOCOL["validation_seed"]), PROTOCOL["validation"]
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

        validation_baseline = base._eval_bundle(
            _source_model()[0].to(device),
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        if base._handoff_baseline_misses(validation_baseline) < int(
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
            selection_key_fn=lambda candidate: base._selection_key(
                candidate,
                val_broad,
                val_gap,
                val_gap_by_arm,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        validation_candidate = base._eval_bundle(
            model,
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        selected_key = list(base._selection_key(
            model,
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ))
        validation_gate = base._gate(
            validation_baseline, validation_candidate, VALIDATION_GATE
        )
        common = {
            "schema_version": 1,
            "kind": "passage_handoff_transition_age_fifo_v1_result",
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
            "supervision": {
                "broad": str(PROTOCOL["broad_supervision_policy"]),
                "handoff_gap": str(PROTOCOL["handoff_supervision_policy"]),
            },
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
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if name.startswith("transition_")
        }
        torch.save({
            "kind": "handoff_transition_geometry_v2_selected_state",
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
        dev_broad, dev_gap, _dev_patterns, dev_gap_by_arm = _build_split(
            "independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
        )
        baseline = base._eval_bundle(
            _source_model()[0].to(device),
            dev_broad,
            dev_gap,
            dev_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        if base._handoff_baseline_misses(baseline) < int(
            POPULATION_GATE["dev_handoff_gap_misses_min"]
        ):
            raise RuntimeError(
                "independent dev handoff-gap baseline has insufficient misses: "
                f"{baseline['handoff_gap']['confusion']}"
            )
        candidate = base._eval_bundle(
            model,
            dev_broad,
            dev_gap,
            dev_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        acceptance = base._gate(baseline, candidate, ACCEPTANCE)
        if acceptance["pass"]:
            torch.save({
                "kind": "handoff_transition_geometry_v2_branch",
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
            "completed", decision=result["decision"], selected_epoch=int(selected_epoch)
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

