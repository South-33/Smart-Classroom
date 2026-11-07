"""Fresh-seed guaranteed-negative supervision challenger for frozen P065.

8801 tests the frozen anonymous pair-compatibility representation. Historical
consumed-train diagnostics identified a separate training-only selectivity gap:
active anonymous transition ticks that are farther than the evaluation association
window from every physical exit truth can still receive no direct exit-negative
event supervision. This fallback keeps the exact 8801 runtime architecture, token,
FIFO, decoder, thresholds, residual capacity and selector unchanged. It only adds
exit-negative supervision at those evaluation-guaranteed-negative active ticks.

No tracker-ID value, cross-camera correspondence, recognition identity, route
identity or ReID enters the learned representation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_decoy_fifo import run as parent
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = parent.SOURCE
AMBIGUITY_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-fifo-ambiguity-gate-v1-result-20261107.json"
)
POOLING_ALIAS_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-same-tick-pooling-alias-v1-result-20261107.json"
)
POOLING_PREVALENCE_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-same-tick-pooling-prevalence-v1-result-20261107.json"
)
DISPERSION_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-within-tick-dispersion-diagnostic-v1-result-20261107.json"
)
AMBIGUITY_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-8101-early-stop-20261107.json"
)
DISPERSION_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-dispersion-fifo-8201-early-stop-20261107.json"
)
NEWEST_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-newest-first-fifo-diagnostic-v1-result-20261107.json"
)
NEWEST_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-newest-fifo-8501-early-stop-20261107.json"
)
PAIR_RELATION_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-newest-first-pair-relation-diagnostic-v1-result-20261107.json"
)
SUPERVISION_GAP_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-supervision-gap-diagnostic-v1-result-20261107.json"
)
SUPERVISION_PREREGISTRATION = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-preregister-20261107.json"
)
MODEL_PARITY_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-model-parity-20261107.json"
)
LAUNCH_CONDITION_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-launch-condition-20261107.json"
)
PAIR_RELATION_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-pair-relation-8801-early-stop-20261107.json"
)
FULL_BATCH_RETIREMENT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-full-batch-fifo-8301-superseded-20261107.json"
)
SELECTOR_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-selection-gate-consistency-audit-v1-result-20261107.json"
)
DECOY_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-decoy-fifo-v1-early-stop-20261107.json"
)
SEED_RETIREMENT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-seed-retirement-20261107.json"
)
BUILD_FAILURE_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-7601-build-failure-20261107.json"
)
ENV_FAILURE_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-7801-env-failure-20261107.json"
)
STAGING_FAILURE_EVIDENCE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-newest-fifo-8401-staging-failure-20261107.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-v1-freeze-20261107.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-v1-result-20261107.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-v1-run-state-20261107.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/handoff-transition-guaranteed-negative-supervision-v1-selected-20261107.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/handoff-transition-guaranteed-negative-supervision-v1-branch-20261107.pt"
)

DEBUG_SEED = 2026129790
EXPERIMENT_PREFIX = "handoff-transition-guaranteed-negative-supervision-v1"
PROTOCOL = deepcopy(parent.PROTOCOL)
PROTOCOL.update({
    "train_seed": 2026128901,
    "validation_seed": 2026128902,
    "independent_dev_seed": 2026128903,
    "model_seed": 2026128904,
    "split_namespace": EXPERIMENT_PREFIX,
    "ambiguity_gate_policy": "partial_consumption_original_source_batch_fraction_v1",
    "consumption_policy": "newest_pending_capacity_first_v1",
    "selection_policy": "safety_budget_excess_then_required_recall_v1",
    "dispersion_policy": "source_batch_mean_mad_nvx_vh_cx_height_span_v1",
    "pair_relation_policy": "absolute_source_destination_mismatch_v1",
    "guaranteed_negative_transition_supervision_policy": (
        "active_exit_transition_farther_than_event_association_from_all_physical_exit_truth_v1"
    ),
})
VALIDATION_GATE = dict(parent.VALIDATION_GATE)
ACCEPTANCE = dict(parent.ACCEPTANCE)
POPULATION_GATE = dict(parent.POPULATION_GATE)
SOURCE_PATHS = tuple(dict.fromkeys((
    *parent.SOURCE_PATHS,
    "pipeline/passage/experiment/handoff_transition_decoy_fifo/run.py",
    "pipeline/passage/experiment/handoff_transition_ambiguity_gate/run.py",
    "pipeline/passage/benchmark/receipts/handoff-fifo-ambiguity-gate-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-same-tick-pooling-alias-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-same-tick-pooling-prevalence-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-within-tick-dispersion-diagnostic-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-8101-early-stop-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-dispersion-fifo-8201-early-stop-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-newest-first-fifo-diagnostic-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-newest-fifo-8501-early-stop-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-newest-first-pair-relation-diagnostic-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-supervision-gap-diagnostic-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-preregister-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-model-parity-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-guaranteed-negative-supervision-launch-condition-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-pair-relation-8801-early-stop-20261107.json",
    "pipeline/passage/experiment/handoff_transition_pair_relation/run.py",
    "pipeline/passage/benchmark/receipts/handoff-transition-full-batch-fifo-8301-superseded-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-selection-gate-consistency-audit-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-decoy-fifo-v1-early-stop-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-seed-retirement-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-7601-build-failure-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-7801-env-failure-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-newest-fifo-8401-staging-failure-20261107.json",
)))


DISPERSION_COMPONENT_DESCRIPTOR_INDICES = (3, 4, 5, 7, 8)
DISPERSION_FEATURE_NAMES = (*parent.GEOMETRY_FEATURE_NAMES, "batch_dispersion")
DISPERSION_FEATURES_PER_BUCKET = len(DISPERSION_FEATURE_NAMES)
DISPERSION_LIFECYCLE_DIM = (
    len(live.CAMERA_ROLES)
    * len(live.LIFECYCLE_EVENT_KINDS)
    * DISPERSION_FEATURES_PER_BUCKET
)
TRANSITION_FEATURE_NAMES = (
    "matched_count",
    *(f"source_{name}" for name in DISPERSION_FEATURE_NAMES[1:]),
    *(f"destination_{name}" for name in parent.GEOMETRY_FEATURE_NAMES[1:]),
    "normalized_age",
    "abs_destination_minus_source_cx",
    "abs_destination_minus_source_cy",
    "abs_destination_minus_source_height",
    "abs_destination_minus_source_normalized_vx_750",
    "abs_destination_minus_source_vh_750",
    "abs_destination_minus_source_observed_span",
)
if len(TRANSITION_FEATURE_NAMES) != 27:
    raise RuntimeError("pair-relation transition feature contract changed")


def _dispersion_lifecycle(example: training.SceneCrossingExample) -> torch.Tensor:
    """Pack existing anonymous means plus one permutation-invariant spread scalar."""

    output = torch.zeros(
        (
            len(example.timestamps_ms),
            len(live.CAMERA_ROLES),
            len(live.LIFECYCLE_EVENT_KINDS),
            DISPERSION_FEATURES_PER_BUCKET,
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
            values = torch.tensor(rows, dtype=torch.float32)
            means = values.mean(dim=0)
            mad = (values - means).abs().mean(dim=0)
            dispersion = mad[list(DISPERSION_COMPONENT_DESCRIPTOR_INDICES)].mean()
            output[index, role_index, kind_index, 0] = min(
                1.0, len(rows) / float(live.MAX_PEOPLE)
            )
            output[index, role_index, kind_index, 1:10] = means
            output[index, role_index, kind_index, 10] = dispersion
    return output.flatten(start_dim=1)


def _with_dispersion(example: training.SceneCrossingExample) -> training.SceneCrossingExample:
    return replace(example, lifecycle_events=_dispersion_lifecycle(example))


def _without_dispersion(example: training.SceneCrossingExample) -> training.SceneCrossingExample:
    if example.lifecycle_events is None:
        return example
    shaped = example.lifecycle_events.reshape(
        -1,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        DISPERSION_FEATURES_PER_BUCKET,
    )
    mean_only = shaped[..., : parent.GEOMETRY_FEATURES_PER_BUCKET].flatten(start_dim=1)
    return replace(example, lifecycle_events=mean_only)


def _build_split(name: str, seed: int, config: Mapping[str, Any]):
    broad_split = f"{EXPERIMENT_PREFIX}-{name}-broad"
    gap_split = f"{EXPERIMENT_PREFIX}-{name}-handoff-gap"
    decoy_split = f"{EXPERIMENT_PREFIX}-{name}-decoy"
    broad_raw = parent._build_broad(broad_split, seed, config)
    broad_patterns = parent.base._broad_pattern_map(broad_split, seed, config)
    gap_raw, gap_patterns, gap_by_arm_raw = parent._build_gap(
        gap_split, seed, int(config["handoff_gap_pairs"])
    )
    decoy_raw, decoy_patterns = parent._build_decoy(
        decoy_split, seed, int(config["handoff_decoy"])
    )
    broad = [_with_dispersion(example) for example in broad_raw]
    gap = [_with_dispersion(example) for example in gap_raw]
    decoy = [_with_dispersion(example) for example in decoy_raw]
    gap_by_world = {example.world_id: example for example in gap}
    gap_by_arm = {
        arm: [gap_by_world[example.world_id] for example in examples]
        for arm, examples in gap_by_arm_raw.items()
    }
    return (
        broad,
        gap,
        decoy,
        {**broad_patterns, **gap_patterns, **decoy_patterns},
        gap_by_arm,
    )


def _selective_training_examples(source, examples, *, thresholds, prominence, device):
    originals = {example.world_id: example for example in examples}
    mean_only = [_without_dispersion(example) for example in examples]
    selected, stats = parent._selective_training_examples(
        source,
        mean_only,
        thresholds=thresholds,
        prominence=prominence,
        device=device,
    )
    selected = [
        replace(example, lifecycle_events=originals[example.world_id].lifecycle_events)
        for example in selected
    ]

    # Training-only fallback: the learned residual can change exit logits only when
    # an anonymous source-loss batch is consumed by an outside birth. Directly mark
    # such active ticks as exit negatives when they are farther than the evaluation
    # association window from *every* physical exit truth in the synthetic world.
    # This uses no actor identity in the model or runtime path; physical truth is
    # available only while constructing synthetic supervision.
    transition_probe = HandoffPairRelationDirectionalModel().to(device).eval()
    exit_index = live.DIRECTIONS.index("exit")
    newly_supervised = 0
    dense_newly_supervised = 0
    active_ticks = 0
    guaranteed_negative_ticks = 0
    output: list[training.SceneCrossingExample] = []
    with torch.inference_mode():
        for example in selected:
            if example.lifecycle_events is None:
                output.append(example)
                continue
            features, _ambiguity = transition_probe._transition_features_and_ambiguity(
                example.lifecycle_events.unsqueeze(0).to(device),
                example.people.unsqueeze(0).to(device),
            )
            active = (features[0, :, 0] > 1e-9).cpu()
            active_ticks += int(active.sum().item())
            guaranteed_negative = _guaranteed_negative_exit_ticks(example, active)
            guaranteed_negative_ticks += int(guaranteed_negative.sum().item())
            if not bool(guaranteed_negative.any().item()):
                output.append(example)
                continue

            supervision = example.event_supervision_mask.clone()
            labels = example.event_labels[:, exit_index, :]
            if bool((labels[guaranteed_negative] > 0.0).any().item()):
                raise RuntimeError(
                    "guaranteed-negative transition overlaps positive exit label support"
                )
            already = (supervision[:, exit_index, :] > 0.0).any(dim=-1)
            fresh = guaranteed_negative & ~already
            count = int(fresh.sum().item())
            newly_supervised += count
            dense_newly_supervised += count * int(example.family == "dense_crowd")
            supervision[guaranteed_negative, exit_index, :] = 1.0
            output.append(replace(example, event_supervision_mask=supervision))

    stats = {
        **stats,
        "active_transition_ticks": active_ticks,
        "guaranteed_negative_transition_ticks": guaranteed_negative_ticks,
        "guaranteed_negative_transition_ticks_newly_supervised": newly_supervised,
        "dense_guaranteed_negative_transition_ticks_newly_supervised": dense_newly_supervised,
    }
    return output, stats


def _guaranteed_negative_exit_ticks(
    example: training.SceneCrossingExample | SimpleNamespace,
    active: torch.Tensor,
) -> torch.Tensor:
    """Return active ticks outside every physical exit association window."""

    negative = active.clone()
    association_ms = float(training.DEFAULT_EVENT_ASSOCIATION_MS)
    for truth in example.truth_events:
        if truth.direction != "exit":
            continue
        negative &= (
            (example.timestamps_ms - float(truth.timestamp_ms)).abs()
            > association_ms + 1e-9
        )
    return negative


class HandoffPairRelationDirectionalModel(
    parent.HandoffAgeFifoTransitionResidualDirectionalModel
):
    """8501 newest-first representation plus deterministic pair mismatch."""

    TRANSITION_DIM = 27

    @staticmethod
    def _lifecycle(
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if lifecycle_events is None:
            return reference.new_zeros((*reference.shape[:2], DISPERSION_LIFECYCLE_DIM))
        if lifecycle_events.shape[-1] != DISPERSION_LIFECYCLE_DIM:
            raise ValueError(
                "dispersion lifecycle dim changed: "
                f"{lifecycle_events.shape[-1]} != {DISPERSION_LIFECYCLE_DIM}"
            )
        return lifecycle_events

    def _transition_features_and_ambiguity(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lifecycle = self._lifecycle(lifecycle_events, reference)
        shaped = lifecycle.reshape(
            *lifecycle.shape[:-1],
            len(live.CAMERA_ROLES),
            len(live.LIFECYCLE_EVENT_KINDS),
            DISPERSION_FEATURES_PER_BUCKET,
        )
        inside = live.CAMERA_ROLES.index("inside")
        outside = live.CAMERA_ROLES.index("outside")
        birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
        loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
        inside_loss = shaped[..., inside, loss, :]
        outside_birth = shaped[..., outside, birth, :]
        batch, steps = inside_loss.shape[:2]
        output: list[torch.Tensor] = []
        ambiguity: list[torch.Tensor] = []
        max_age_ms = float(PROTOCOL["transition_max_age_ms"])
        sample_ms = float(live.SAMPLE_PERIOD_MS)
        queue_steps = int(math.floor(max_age_ms / sample_ms + 1e-9)) + 1
        descriptor_dim = DISPERSION_FEATURES_PER_BUCKET - 1
        pending_count = lifecycle.new_zeros(batch, queue_steps)
        pending_desc = lifecycle.new_zeros(batch, queue_steps, descriptor_dim)
        pending_source_batch_count = lifecycle.new_zeros(batch, queue_steps)
        age = (
            torch.arange(queue_steps, device=lifecycle.device, dtype=lifecycle.dtype)
            * sample_ms
            / max_age_ms
        ).clamp(0.0, 1.0)

        def oldest_first_amount(counts: torch.Tensor, amount: torch.Tensor) -> torch.Tensor:
            oldest = counts.flip(dims=(1,))
            before = oldest.cumsum(dim=1) - oldest
            take = torch.minimum(oldest, (amount[:, None] - before).clamp(min=0.0))
            return take.flip(dims=(1,))

        def newest_first_amount(counts: torch.Tensor, amount: torch.Tensor) -> torch.Tensor:
            before = counts.cumsum(dim=1) - counts
            return torch.minimum(counts, (amount[:, None] - before).clamp(min=0.0))

        for index in range(steps):
            pending_count = torch.cat(
                (pending_count.new_zeros(batch, 1), pending_count[:, :-1]), dim=1
            )
            pending_desc = torch.cat(
                (pending_desc.new_zeros(batch, 1, descriptor_dim), pending_desc[:, :-1]),
                dim=1,
            )
            pending_source_batch_count = torch.cat(
                (
                    pending_source_batch_count.new_zeros(batch, 1),
                    pending_source_batch_count[:, :-1],
                ),
                dim=1,
            )

            current_loss = inside_loss[:, index]
            loss_count = current_loss[:, 0].clamp(min=0.0)
            pending_count[:, 0] = loss_count
            pending_desc[:, 0] = current_loss[:, 1:]
            pending_source_batch_count[:, 0] = loss_count

            overflow = (pending_count.sum(dim=1) - 1.0).clamp(min=0.0)
            dropped = oldest_first_amount(pending_count, overflow)
            pending_count = (pending_count - dropped).clamp(min=0.0)
            present = pending_count > 1e-9
            pending_desc = torch.where(
                present[..., None], pending_desc, torch.zeros_like(pending_desc)
            )
            pending_source_batch_count = torch.where(
                present,
                pending_source_batch_count,
                torch.zeros_like(pending_source_batch_count),
            )

            current_birth = outside_birth[:, index]
            birth_count = current_birth[:, 0].clamp(min=0.0)
            consumed = newest_first_amount(pending_count, birth_count)
            matched_count = consumed.sum(dim=1)
            active = matched_count > 1e-9
            safe = matched_count.clamp(min=1e-9)
            source_desc = (pending_desc * consumed[..., None]).sum(dim=1) / safe[:, None]
            matched_age = (consumed * age[None, :]).sum(dim=1) / safe
            source_batch_count = (
                pending_source_batch_count * consumed
            ).sum(dim=1) / safe
            ambiguity_gate = (
                matched_count / source_batch_count.clamp(min=1e-9)
            ).clamp(min=0.0, max=1.0)
            ambiguity_gate = ambiguity_gate * active.to(ambiguity_gate.dtype)
            relation = torch.stack((
                (current_birth[:, 6] - source_desc[:, 5]).abs(),
                (current_birth[:, 7] - source_desc[:, 6]).abs(),
                (current_birth[:, 8] - source_desc[:, 7]).abs(),
                (current_birth[:, 4] - source_desc[:, 3]).abs(),
                (current_birth[:, 5] - source_desc[:, 4]).abs(),
                (current_birth[:, 9] - source_desc[:, 8]).abs(),
            ), dim=-1)
            token = torch.cat((
                matched_count[:, None],
                source_desc,
                current_birth[:, 1:parent.GEOMETRY_FEATURES_PER_BUCKET],
                matched_age[:, None],
                relation,
            ), dim=-1)
            token = token * active[:, None].to(token.dtype)
            output.append(token)
            ambiguity.append(ambiguity_gate)

            pending_count = (pending_count - consumed).clamp(min=0.0)
            present = pending_count > 1e-9
            pending_desc = torch.where(
                present[..., None], pending_desc, torch.zeros_like(pending_desc)
            )
            pending_source_batch_count = torch.where(
                present,
                pending_source_batch_count,
                torch.zeros_like(pending_source_batch_count),
            )

        return torch.stack(output, dim=1), torch.stack(ambiguity, dim=1)

    def _transition_features(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        features, _ambiguity = self._transition_features_and_ambiguity(
            lifecycle_events, reference
        )
        return features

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
        transition, ambiguity = self._transition_features_and_ambiguity(
            lifecycle_events, people
        )
        active = (transition[..., :1].abs() > 1e-9).to(base_logits.dtype)
        source_exit = base_logits[..., 1, :]
        features = torch.cat((transition, source_exit * active), dim=-1)
        delta = self.transition_head(torch.relu(self.transition_input(features)))
        delta = delta * ambiguity[..., None].to(delta.dtype)
        return torch.stack((base_logits[..., 0, :], source_exit + delta), dim=-2)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = HandoffPairRelationDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"transition_input.weight", "transition_head.weight"}
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(f"unexpected pair-relation load result: {loaded}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in expected)
    return model


def _gain(base: Mapping[str, Any], candidate: Mapping[str, Any], name: str) -> int:
    return int(candidate["confusion"][name]) - int(base["confusion"][name])


def _budget_key_for_bundles(
    baseline_bundle: Mapping[str, Any],
    candidate: Mapping[str, Any],
    baseline_decoy: Mapping[str, Any],
    candidate_decoy: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> tuple[float, ...]:
    """Rank safety-budget excess before required recall, then optional quality."""

    bb, cb = baseline_bundle["broad"], candidate["broad"]
    bh, ch = baseline_bundle["handoff_gap"], candidate["handoff_gap"]
    bdc, cdc = baseline_decoy["confusion"], candidate_decoy["confusion"]

    def excess(delta: int, allowed: int) -> int:
        return max(0, int(delta) - int(allowed))

    safety = [
        excess(_gain(bh, ch, "fp"), contract["handoff_fp_increase_max"]),
        excess(
            int(ch["duplicates"]) - int(bh["duplicates"]),
            contract["handoff_duplicate_increase_max"],
        ),
        excess(
            int(ch["wrong_direction"]) - int(bh["wrong_direction"]),
            contract["handoff_wrong_direction_increase_max"],
        ),
        max(
            0,
            int(bb["confusion"]["tp"])
            - int(cb["confusion"]["tp"])
            - int(contract["broad_tp_regression_max"]),
        ),
        excess(_gain(bb, cb, "fp"), contract["broad_fp_increase_max"]),
        excess(
            int(cb["duplicates"]) - int(bb["duplicates"]),
            contract["broad_duplicate_increase_max"],
        ),
        excess(
            int(cb["wrong_direction"]) - int(bb["wrong_direction"]),
            contract["broad_wrong_direction_increase_max"],
        ),
        excess(int(cdc["fp"]) - int(bdc["fp"]), contract["decoy_fp_increase_max"]),
        excess(
            int(candidate_decoy["duplicates"]) - int(baseline_decoy["duplicates"]),
            contract["decoy_duplicate_increase_max"],
        ),
        excess(
            int(candidate_decoy["wrong_direction"])
            - int(baseline_decoy["wrong_direction"]),
            contract["decoy_wrong_direction_increase_max"],
        ),
    ]
    for family in parent.base.BROAD_FAMILIES:
        delta = parent.base._family_error(cb, family) - parent.base._family_error(bb, family)
        safety.append(excess(delta, contract["broad_family_error_increase_max"]))

    handoff_gain = _gain(bh, ch, "tp")
    arm_gains = [
        _gain(
            baseline_bundle["handoff_gap_by_arm"][arm],
            candidate["handoff_gap_by_arm"][arm],
            "tp",
        )
        for arm in ("gap_600ms", "gap_1200ms")
    ]
    recall_deficits = [
        max(0, int(contract["handoff_tp_gain_min"]) - handoff_gain),
        *[
            max(0, int(contract["handoff_each_arm_tp_gain_min"]) - gain)
            for gain in arm_gains
        ],
    ]
    broad_tp_gain = _gain(bb, cb, "tp")
    return tuple(float(value) for value in (
        max(safety, default=0),
        sum(safety),
        *safety,
        max(recall_deficits, default=0),
        sum(recall_deficits),
        *recall_deficits,
        -min(arm_gains),
        -handoff_gain,
        -broad_tp_gain,
        int(cb["confusion"]["fp"]),
        int(cb["duplicates"]),
        int(cb["wrong_direction"]),
        int(cdc["fp"]),
        int(candidate_decoy["duplicates"]),
        int(candidate_decoy["wrong_direction"]),
    ))


def _budget_selection_key(
    model,
    broad,
    gap,
    gap_by_arm,
    decoy,
    *,
    baseline_bundle,
    baseline_decoy,
    contract,
    thresholds,
    prominence,
    device,
) -> tuple[float, ...]:
    candidate = parent.base._eval_bundle(
        model,
        broad,
        gap,
        gap_by_arm,
        thresholds=thresholds,
        prominence=prominence,
        device=device,
    )
    candidate_decoy = parent._eval_decoy(
        model,
        decoy,
        thresholds=thresholds,
        prominence=prominence,
        device=device,
    )
    return _budget_key_for_bundles(
        baseline_bundle,
        candidate,
        baseline_decoy,
        candidate_decoy,
        contract,
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_handoff_transition_guaranteed_negative_supervision_v1_run_state",
        "date": "2026-11-07",
        "stage": stage,
        "helper_sha256": _portable_text_sha256(Path(__file__)),
        "train_seed": int(PROTOCOL["train_seed"]),
        "validation_seed": int(PROTOCOL["validation_seed"]),
        "independent_dev_seed": int(PROTOCOL["independent_dev_seed"]),
        "model_seed": int(PROTOCOL["model_seed"]),
        **extra,
    })


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    inherited = parent._technical_smoke()
    source, _metadata, _digest = parent._source_model()
    model = _candidate_model(source, DEBUG_SEED).eval()
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if trainable != ["transition_input.weight", "transition_head.weight"]:
        raise RuntimeError(f"dispersion challenger changed trainable parameters: {trainable}")

    # The negative rule is intentionally conservative at the evaluation boundary:
    # exactly +/-3 s from any physical exit remains protected. Non-exit truth must
    # not affect the mask.
    negative_probe = SimpleNamespace(
        timestamps_ms=torch.tensor([0.0, 3000.0, 3000.1, 4000.0, 10000.0]),
        truth_events=(
            SimpleNamespace(direction="exit", timestamp_ms=0.0),
            SimpleNamespace(direction="exit", timestamp_ms=7000.0),
            SimpleNamespace(direction="entry", timestamp_ms=3000.1),
        ),
    )
    negative_mask = _guaranteed_negative_exit_ticks(
        negative_probe, torch.ones(5, dtype=torch.bool)
    )
    expected_negative_mask = torch.tensor([False, False, True, False, False])
    if not torch.equal(negative_mask, expected_negative_mask):
        raise RuntimeError(
            "guaranteed-negative association-boundary smoke failed: "
            f"{negative_mask.tolist()}"
        )

    # Reproduce the proven mean-pooling collision through the new packer.
    snapshot = dict(
        confidence=0.8,
        association_cost=0.1,
        association_margin=0.3,
        vx_750=-0.06,
        vh_750=0.1,
        cy=0.6,
        height=0.3,
        observed_span_ms=750.0,
    )

    def packed_for(cx_values: Sequence[float]) -> torch.Tensor:
        edges = tuple(
            SimpleNamespace(
                kind="loss",
                camera_role="inside",
                local_track_id=index + 1,
                snapshot=SimpleNamespace(cx=float(cx), **snapshot),
            )
            for index, cx in enumerate(cx_values)
        )
        example = SimpleNamespace(
            timestamps_ms=torch.tensor([50.0]),
            endpoint_edges=(edges,),
        )
        return _dispersion_lifecycle(example)

    packed_wide = packed_for((0.2, 0.8))
    packed_narrow = packed_for((0.4, 0.6))
    shaped_wide = packed_wide.reshape(
        1,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        DISPERSION_FEATURES_PER_BUCKET,
    )
    shaped_narrow = packed_narrow.reshape_as(shaped_wide)
    inside = live.CAMERA_ROLES.index("inside")
    outside = live.CAMERA_ROLES.index("outside")
    birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
    loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
    mean_delta = float(
        (
            shaped_wide[..., : parent.GEOMETRY_FEATURES_PER_BUCKET]
            - shaped_narrow[..., : parent.GEOMETRY_FEATURES_PER_BUCKET]
        ).abs().max().item()
    )
    wide_dispersion = float(shaped_wide[0, inside, loss, -1].item())
    narrow_dispersion = float(shaped_narrow[0, inside, loss, -1].item())
    alias_break = abs(wide_dispersion - narrow_dispersion)
    permutation_error = float((packed_wide - packed_for((0.8, 0.2))).abs().max().item())
    if (
        mean_delta > 0.0
        or abs(wide_dispersion - 0.06) > 1e-6
        or abs(narrow_dispersion - 0.02) > 1e-6
        or alias_break < 0.039
        or permutation_error > 0.0
    ):
        raise RuntimeError(
            "dispersion alias smoke failed "
            f"mean={mean_delta} wide={wide_dispersion} narrow={narrow_dispersion} "
            f"perm={permutation_error}"
        )

    # Confirm the extra source statistic survives the FIFO transition token,
    # not only the lifecycle packing step. Use the same destination birth for
    # both aliased source batches so dispersion is the sole token difference.
    transition_wide = torch.zeros(1, 2, DISPERSION_LIFECYCLE_DIM)
    transition_narrow = torch.zeros_like(transition_wide)
    transition_wide_shaped = transition_wide.reshape(
        1, 2, len(live.CAMERA_ROLES), len(live.LIFECYCLE_EVENT_KINDS),
        DISPERSION_FEATURES_PER_BUCKET,
    )
    transition_narrow_shaped = transition_narrow.reshape_as(transition_wide_shaped)
    transition_wide_shaped[0, 0, inside, loss] = shaped_wide[0, inside, loss]
    transition_narrow_shaped[0, 0, inside, loss] = shaped_narrow[0, inside, loss]
    for shaped in (transition_wide_shaped, transition_narrow_shaped):
        shaped[0, 1, outside, birth, 0] = 0.125
        shaped[0, 1, outside, birth, 1:10] = torch.tensor(
            [0.9, 0.1, 0.4, 0.2, 0.1, 0.7, 0.6, 0.3, 0.4]
        )
    token_wide, _ = model._transition_features_and_ambiguity(
        transition_wide, torch.zeros(1, 2, 1)
    )
    token_narrow, _ = model._transition_features_and_ambiguity(
        transition_narrow, torch.zeros(1, 2, 1)
    )
    transition_alias_break = float(
        (token_wide[:, 1] - token_narrow[:, 1]).abs().max().item()
    )
    if transition_alias_break < 0.039:
        raise RuntimeError(
            "dispersion vanished before transition head: "
            f"token_delta={transition_alias_break}"
        )

    # Preserve the 8101 partial-consumption gate exactly when dispersion is equal.
    steps = 4
    people = torch.zeros(
        1, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM
    )
    mask = torch.zeros(
        1, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, dtype=torch.bool
    )
    camera = torch.zeros(
        1, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM
    )
    single = torch.zeros(1, steps, DISPERSION_LIFECYCLE_DIM)
    multi = torch.zeros_like(single)
    full = torch.zeros_like(single)
    single_shaped = single.reshape(
        1, steps, len(live.CAMERA_ROLES), len(live.LIFECYCLE_EVENT_KINDS),
        DISPERSION_FEATURES_PER_BUCKET,
    )
    multi_shaped = multi.reshape_as(single_shaped)
    full_shaped = full.reshape_as(single_shaped)
    descriptor = torch.tensor([0.8, 0.1, 0.3, -0.2, 0.1, 0.4, 0.6, 0.3, 0.5, 0.0])
    destination = torch.tensor([0.9, 0.1, 0.4, 0.2, 0.1, 0.7, 0.6, 0.3, 0.4, 0.0])
    single_shaped[0, 0, inside, loss, 0] = 0.125
    multi_shaped[0, 0, inside, loss, 0] = 0.5
    full_shaped[0, 0, inside, loss, 0] = 0.5
    single_shaped[0, 0, inside, loss, 1:] = descriptor
    multi_shaped[0, 0, inside, loss, 1:] = descriptor
    full_shaped[0, 0, inside, loss, 1:] = descriptor
    single_shaped[0, 1, outside, birth, 0] = 0.125
    multi_shaped[0, 1, outside, birth, 0] = 0.125
    full_shaped[0, 1, outside, birth, 0] = 0.5
    single_shaped[0, 1, outside, birth, 1:] = destination
    multi_shaped[0, 1, outside, birth, 1:] = destination
    full_shaped[0, 1, outside, birth, 1:] = destination
    single_token, single_gate = model._transition_features_and_ambiguity(single, people)
    multi_token, multi_gate = model._transition_features_and_ambiguity(multi, people)
    _full_token, full_gate = model._transition_features_and_ambiguity(full, people)
    gate_token_delta = float((single_token[:, 1] - multi_token[:, 1]).abs().max().item())
    one_gate = float(single_gate[0, 1].item())
    four_gate = float(multi_gate[0, 1].item())
    full_four_gate = float(full_gate[0, 1].item())

    epoch0 = model(people, mask, camera, single)
    p065 = live.SceneCrossingDirectionalModel.forward(model, people, mask, camera, single)
    epoch0_error = float((epoch0 - p065).abs().max().item())

    torch.manual_seed(DEBUG_SEED + 1)
    with torch.no_grad():
        model.transition_input.weight.normal_(0.0, 0.03)
        model.transition_head.weight.normal_(0.0, 0.03)
    baseline = live.SceneCrossingDirectionalModel.forward(model, people, mask, camera, single)
    single_logits = model(people, mask, camera, single)
    multi_logits = model(people, mask, camera, multi)
    single_delta = (single_logits[..., 1, :] - baseline[..., 1, :])[0, 1]
    multi_delta = (multi_logits[..., 1, :] - baseline[..., 1, :])[0, 1]
    nonzero = single_delta.abs() > 1e-8
    ratios = (multi_delta[nonzero] / single_delta[nonzero]).abs()
    residual_ratio = float(ratios.mean().item()) if bool(nonzero.any()) else 0.0
    residual_scale_error = float(
        (multi_delta - 0.25 * single_delta).abs().max().item()
    )

    # Prove that only consumption order changed. Two singleton source batches are
    # pending when one destination birth arrives; newest-first must consume the
    # second source batch while keeping the same one-shot count and gate semantics.
    ordered = torch.zeros(1, 4, DISPERSION_LIFECYCLE_DIM)
    ordered_shaped = ordered.reshape(
        1, 4, len(live.CAMERA_ROLES), len(live.LIFECYCLE_EVENT_KINDS),
        DISPERSION_FEATURES_PER_BUCKET,
    )
    older_descriptor = descriptor.clone()
    newer_descriptor = descriptor.clone()
    older_descriptor[5] = 0.2
    newer_descriptor[5] = 0.8
    ordered_shaped[0, 0, inside, loss, 0] = 0.125
    ordered_shaped[0, 0, inside, loss, 1:] = older_descriptor
    ordered_shaped[0, 1, inside, loss, 0] = 0.125
    ordered_shaped[0, 1, inside, loss, 1:] = newer_descriptor
    ordered_shaped[0, 2, outside, birth, 0] = 0.125
    ordered_shaped[0, 2, outside, birth, 1:] = destination
    ordered_token, ordered_gate = model._transition_features_and_ambiguity(
        ordered, torch.zeros(1, 4, 1)
    )
    selected_source_cx = float(ordered_token[0, 2, 6].item())
    selected_source_age = float(ordered_token[0, 2, 20].item())
    expected_relation = torch.tensor([0.1, 0.0, 0.0, 0.4, 0.0, 0.1])
    pair_relation_error = float(
        (ordered_token[0, 2, 21:] - expected_relation).abs().max().item()
    )
    expected_newest_age = float(live.SAMPLE_PERIOD_MS) / float(
        PROTOCOL["transition_max_age_ms"]
    )
    ordered_gate_value = float(ordered_gate[0, 2].item())
    if (
        gate_token_delta > 0.0
        or abs(one_gate - 1.0) > 1e-6
        or abs(four_gate - 0.25) > 1e-6
        or abs(full_four_gate - 1.0) > 1e-6
        or epoch0_error > 0.0
        or not bool(nonzero.any())
        or residual_scale_error > 5e-7
        or abs(selected_source_cx - 0.8) > 1e-6
        or abs(selected_source_age - expected_newest_age) > 1e-6
        or pair_relation_error > 1e-6
        or abs(ordered_gate_value - 1.0) > 1e-6
    ):
        raise RuntimeError(
            "pair-relation invariant smoke failed "
            f"token={gate_token_delta} one={one_gate} partial={four_gate} "
            f"full={full_four_gate} epoch0={epoch0_error} ratio={residual_ratio} "
            f"scale_error={residual_scale_error} "
            f"source_cx={selected_source_cx} source_age={selected_source_age} "
            f"pair_relation_error={pair_relation_error} "
            f"order_gate={ordered_gate_value}"
        )
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable_parameters != 496:
        raise RuntimeError(f"unexpected pair-relation trainable parameters: {trainable_parameters}")
    return {
        **inherited,
        "mean_only_collision_max_abs_delta": mean_delta,
        "wide_source_batch_dispersion": wide_dispersion,
        "narrow_source_batch_dispersion": narrow_dispersion,
        "dispersion_alias_break_abs_delta": alias_break,
        "transition_alias_break_abs_delta": transition_alias_break,
        "permutation_invariance_max_abs_error": permutation_error,
        "clean_single_source_gate": one_gate,
        "partial_one_of_four_gate": four_gate,
        "full_four_source_gate": full_four_gate,
        "partial_residual_delta_ratio": residual_ratio,
        "partial_residual_scale_max_abs_error": residual_scale_error,
        "newest_first_selected_source_cx": selected_source_cx,
        "newest_first_selected_source_age": selected_source_age,
        "newest_first_expected_source_age": expected_newest_age,
        "newest_first_selected_gate": ordered_gate_value,
        "pair_relation_expected_max_abs_error": pair_relation_error,
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "dispersion_lifecycle_dim": DISPERSION_LIFECYCLE_DIM,
        "transition_dim": model.TRANSITION_DIM,
        "transition_feature_names": list(TRANSITION_FEATURE_NAMES),
        "trainable_parameters": trainable_parameters,
        "additional_trainable_parameters_vs_8101": trainable_parameters - 384,
        "additional_trainable_parameters_vs_8501": trainable_parameters - 400,
        "guaranteed_negative_association_boundary_mask": negative_mask.tolist(),
    }


@torch.inference_mode()
def _clean_path_smoke() -> dict[str, Any]:
    source, _metadata, _digest = parent._source_model()
    model = _candidate_model(source, DEBUG_SEED).eval()
    gap_raw, _patterns, _by_arm = parent._build_gap(
        f"{EXPERIMENT_PREFIX}-debug-gap",
        DEBUG_SEED + 101,
        2,
    )
    gap = [_with_dispersion(example) for example in gap_raw]
    decoy_raw, _patterns = parent._build_decoy(
        f"{EXPERIMENT_PREFIX}-debug-decoy",
        DEBUG_SEED + 102,
        4,
    )
    decoy = [_with_dispersion(example) for example in decoy_raw]

    def stats(examples: Sequence[training.SceneCrossingExample]) -> dict[str, Any]:
        gates: list[float] = []
        active_dispersion: list[float] = []
        for example in examples:
            features, ambiguity = model._transition_features_and_ambiguity(
                example.lifecycle_events.unsqueeze(0),
                example.people.unsqueeze(0),
            )
            active = features[..., 0] > 1e-9
            gates.extend(float(value) for value in ambiguity[active].tolist())
            shaped = example.lifecycle_events.reshape(
                -1,
                len(live.CAMERA_ROLES),
                len(live.LIFECYCLE_EVENT_KINDS),
                DISPERSION_FEATURES_PER_BUCKET,
            )
            lifecycle_active = shaped[..., 0] > 1e-9
            active_dispersion.extend(
                float(value)
                for value in shaped[..., -1][lifecycle_active].tolist()
            )
        return {
            "worlds": len(examples),
            "active_transitions": len(gates),
            "gate_min": min(gates) if gates else None,
            "gate_max": max(gates) if gates else None,
            "subunit_gate_transitions": sum(value < 1.0 - 1e-6 for value in gates),
            "max_active_bucket_dispersion": max(active_dispersion, default=0.0),
        }

    gap_stats = stats(gap)
    decoy_stats = stats(decoy)
    if (
        int(gap_stats["active_transitions"]) < 1
        or int(decoy_stats["active_transitions"]) < 1
        or float(gap_stats["gate_min"] or 0.0) < 1.0 - 1e-6
        or float(decoy_stats["gate_min"] or 0.0) < 1.0 - 1e-6
        or float(gap_stats["max_active_bucket_dispersion"]) > 1e-6
        or float(decoy_stats["max_active_bucket_dispersion"]) > 1e-6
    ):
        raise RuntimeError(
            f"dispersion changed clean debug paths: gap={gap_stats} decoy={decoy_stats}"
        )
    return {
        "handoff_gap": gap_stats,
        "handoff_decoy": decoy_stats,
        "gap_seed": DEBUG_SEED + 101,
        "decoy_seed": DEBUG_SEED + 102,
        "seed_policy": "technical-only smoke; never reused for train/validation/dev",
    }


def _selector_smoke() -> dict[str, Any]:
    # Reproduce the pre-registered selector counterexample through the actual
    # bundle-ranking function, before any fresh validation population exists.
    def metrics(tp: int, fp: int, duplicates: int = 0, wrong: int = 0):
        return {
            "confusion": {"tp": tp, "fp": fp, "fn": 0},
            "duplicates": duplicates,
            "wrong_direction": wrong,
            "by_family": {},
        }

    baseline = {
        "broad": metrics(193, 26, 8, 5),
        "handoff_gap": metrics(10, 0),
        "handoff_gap_by_arm": {
            "gap_600ms": metrics(3, 0),
            "gap_1200ms": metrics(3, 0),
        },
    }
    optional_safety_no_recall = {
        "broad": metrics(193, 25, 8, 5),
        "handoff_gap": metrics(10, 0),
        "handoff_gap_by_arm": {
            "gap_600ms": metrics(3, 0),
            "gap_1200ms": metrics(3, 0),
        },
    }
    gate_feasible = {
        "broad": metrics(193, 26, 8, 5),
        "handoff_gap": metrics(12, 0),
        "handoff_gap_by_arm": {
            "gap_600ms": metrics(4, 0),
            "gap_1200ms": metrics(4, 0),
        },
    }
    unsafe_recall = {
        **gate_feasible,
        "broad": metrics(193, 27, 8, 5),
    }
    clean_decoy = {"confusion": {"tp": 0, "fp": 0, "fn": 0}, "duplicates": 0, "wrong_direction": 0}
    no_recall_key = _budget_key_for_bundles(
        baseline, optional_safety_no_recall, clean_decoy, clean_decoy, VALIDATION_GATE
    )
    pass_key = _budget_key_for_bundles(
        baseline, gate_feasible, clean_decoy, clean_decoy, VALIDATION_GATE
    )
    unsafe_key = _budget_key_for_bundles(
        baseline, unsafe_recall, clean_decoy, clean_decoy, VALIDATION_GATE
    )
    if not pass_key < no_recall_key or not no_recall_key < unsafe_key:
        raise RuntimeError(
            "budget-consistent selector counterexample changed "
            f"pass={pass_key} no_recall={no_recall_key} unsafe={unsafe_key}"
        )
    return {
        "rule": "all safety-budget excess precedes required recall deficit",
        "gate_feasible_outranks_optional_safety_without_recall": True,
        "zero_regression_without_recall_outranks_unsafe_recall": True,
        "gate_feasible_key": list(pass_key),
        "optional_safety_no_recall_key": list(no_recall_key),
        "unsafe_recall_key": list(unsafe_key),
        "evidence_sha256": _portable_text_sha256(SELECTOR_EVIDENCE),
    }


def _portable_text_sha256(path: Path) -> str:
    """Hash source semantics independent of checkout newline convention."""

    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(content).hexdigest()


def _source_hashes() -> dict[str, str]:
    return {path: _portable_text_sha256(ROOT / path) for path in SOURCE_PATHS}


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("guaranteed-negative-supervision handoff artifacts already exist")
    ambiguity = json.loads(AMBIGUITY_EVIDENCE.read_text(encoding="utf-8"))
    pooling_alias = json.loads(POOLING_ALIAS_EVIDENCE.read_text(encoding="utf-8"))
    pooling_prevalence = json.loads(POOLING_PREVALENCE_EVIDENCE.read_text(encoding="utf-8"))
    dispersion_evidence = json.loads(DISPERSION_EVIDENCE.read_text(encoding="utf-8"))
    ambiguity_rejection = json.loads(AMBIGUITY_REJECTION.read_text(encoding="utf-8"))
    dispersion_rejection = json.loads(DISPERSION_REJECTION.read_text(encoding="utf-8"))
    newest_evidence = json.loads(NEWEST_EVIDENCE.read_text(encoding="utf-8"))
    newest_rejection = json.loads(NEWEST_REJECTION.read_text(encoding="utf-8"))
    pair_relation_evidence = json.loads(PAIR_RELATION_EVIDENCE.read_text(encoding="utf-8"))
    supervision_gap = json.loads(SUPERVISION_GAP_EVIDENCE.read_text(encoding="utf-8"))
    supervision_preregistration = json.loads(
        SUPERVISION_PREREGISTRATION.read_text(encoding="utf-8")
    )
    model_parity = json.loads(MODEL_PARITY_EVIDENCE.read_text(encoding="utf-8"))
    launch_condition = json.loads(LAUNCH_CONDITION_EVIDENCE.read_text(encoding="utf-8"))
    pair_relation_rejection = json.loads(PAIR_RELATION_REJECTION.read_text(encoding="utf-8"))
    full_batch_retirement = json.loads(FULL_BATCH_RETIREMENT.read_text(encoding="utf-8"))
    selector = json.loads(SELECTOR_EVIDENCE.read_text(encoding="utf-8"))
    rejection = json.loads(DECOY_REJECTION.read_text(encoding="utf-8"))
    seed_retirement = json.loads(SEED_RETIREMENT.read_text(encoding="utf-8"))
    build_failure = json.loads(BUILD_FAILURE_EVIDENCE.read_text(encoding="utf-8"))
    env_failure = json.loads(ENV_FAILURE_EVIDENCE.read_text(encoding="utf-8"))
    staging_failure = json.loads(STAGING_FAILURE_EVIDENCE.read_text(encoding="utf-8"))
    if ambiguity.get("reviewed_real_used") is not False:
        raise RuntimeError("ambiguity evidence unexpectedly used reviewed real")
    if pooling_alias.get("reviewed_real_used") is not False:
        raise RuntimeError("pooling alias evidence unexpectedly used reviewed real")
    if pooling_prevalence.get("reviewed_real_used") is not False:
        raise RuntimeError("pooling prevalence evidence unexpectedly used reviewed real")
    if dispersion_evidence.get("reviewed_real_used") is not False:
        raise RuntimeError("dispersion diagnostic unexpectedly used reviewed real")
    if ambiguity_rejection.get("decision") != "intentional_early_reject_before_independent_dev":
        raise RuntimeError("8101 rejection evidence changed")
    if ambiguity_rejection.get("reviewed_real_used") is not False:
        raise RuntimeError("8101 rejection unexpectedly used reviewed real")
    if dispersion_rejection.get("decision") != "intentional_early_reject_before_independent_dev":
        raise RuntimeError("8201 rejection evidence changed")
    if dispersion_rejection.get("reviewed_real_used") is not False:
        raise RuntimeError("8201 rejection unexpectedly used reviewed real")
    if newest_evidence.get("reviewed_real_used") is not False:
        raise RuntimeError("newest-first diagnostic unexpectedly used reviewed real")
    if newest_rejection.get("decision") != "intentional_early_reject_before_independent_dev":
        raise RuntimeError("8501 rejection evidence changed")
    if newest_rejection.get("reviewed_real_used") is not False or newest_rejection.get("independent_dev_generated") is not False:
        raise RuntimeError("8501 unexpectedly used protected evaluation")
    if pair_relation_evidence.get("reviewed_real_used") is not False or pair_relation_evidence.get("fresh_validation_evidence") is not False:
        raise RuntimeError("pair-relation diagnostic used protected evidence")
    if pair_relation_evidence.get("probe", {}).get("augmented_better_on_all_salts") is not True:
        raise RuntimeError("pair-relation diagnostic no longer supports the challenger")
    if supervision_gap.get("reviewed_real_used") is not False or supervision_gap.get("fresh_validation_evidence") is not False:
        raise RuntimeError("supervision-gap diagnostic used protected evidence")
    if supervision_gap.get("transition_coverage", {}).get("guaranteed_negative_unsupervised") != 100:
        raise RuntimeError("supervision-gap transition population changed")
    if supervision_gap.get("transition_coverage", {}).get("dense_crowd", {}).get("guaranteed_negative_unsupervised") != 87:
        raise RuntimeError("dense supervision-gap population changed")
    if supervision_preregistration.get("decision") != "preregister_fallback_only_if_8801_fails":
        raise RuntimeError("guaranteed-negative supervision preregistration changed")
    if supervision_preregistration.get("reviewed_real_used") is not False:
        raise RuntimeError("supervision preregistration unexpectedly used reviewed real")
    if model_parity.get("reviewed_real_used") is not False or model_parity.get("fresh_validation_evidence") is not False:
        raise RuntimeError("model-parity invariant used protected evidence")
    if any(float(value) != 0.0 for value in model_parity.get("result", {}).values()):
        raise RuntimeError("8901 no longer has exact 8801 runtime/model parity")
    if launch_condition.get("decision") != "8901_is_eligible_only_for_recall_plus_safety_failure":
        raise RuntimeError("8901 launch-condition preregistration changed")
    if launch_condition.get("reviewed_real_used") is not False or launch_condition.get("fresh_validation_evidence") is not False:
        raise RuntimeError("8901 launch condition used protected evidence")
    if pair_relation_rejection.get("decision") != "intentional_early_reject_before_independent_dev":
        raise RuntimeError("8801 must fail validation before 8901 can freeze")
    if pair_relation_rejection.get("reviewed_real_used") is not False:
        raise RuntimeError("8801 unexpectedly used reviewed real before rejection")
    if pair_relation_rejection.get("independent_dev_generated") is not False:
        raise RuntimeError("8801 unexpectedly opened independent dev before rejection")
    observed_epochs = [
        value for value in pair_relation_rejection.get("epoch_observations", {}).values()
        if isinstance(value, Mapping)
    ]
    if not any(
        int(value.get("handoff_tp_gain", 0)) >= 1
        and int(value.get("safety_budget_excess_max", 0)) >= 1
        for value in observed_epochs
    ):
        raise RuntimeError("8801 failure mode does not justify supervision-only 8901")
    if full_batch_retirement.get("decision") != "retire_after_partial_train_generation":
        raise RuntimeError("8301 retirement evidence changed")
    if full_batch_retirement.get("reviewed_real_used") is not False:
        raise RuntimeError("8301 retirement unexpectedly used reviewed real")
    if selector.get("reviewed_real_used") is not False:
        raise RuntimeError("selector evidence unexpectedly used reviewed real")
    if rejection.get("decision") != "intentional_early_reject_before_independent_dev":
        raise RuntimeError("7401 rejection evidence changed")
    if seed_retirement.get("decision") != "retire_entire_7501_family_conservatively":
        raise RuntimeError("ambiguity-gate seed-retirement evidence changed")
    if build_failure.get("decision") != "retire_entire_7601_family_after_generation_contract_failure":
        raise RuntimeError("ambiguity-gate 7601 build-failure evidence changed")
    if env_failure.get("decision") != "retire_entire_7801_family_after_environment_failure":
        raise RuntimeError("ambiguity-gate 7801 environment-failure evidence changed")
    if staging_failure.get("decision") != "retire_entire_8401_family_conservatively":
        raise RuntimeError("8401 staging-failure evidence changed")
    source, metadata, digest = parent._source_model()
    del source
    smoke = _technical_smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_transition_guaranteed_negative_supervision_v1_freeze",
        "date": "2026-11-07",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "After 8801 fails validation, can direct exit-negative event supervision on active "
            "anonymous transition ticks that are farther than 3 s from every physical exit truth "
            "remove dense false-event regressions while preserving sparse-handoff recall?"
        ),
        "architecture": (
            "Keep the exact frozen 8801 runtime/model architecture: newest-first anonymous FIFO, "
            "27D pair-relation token, 3 s age-separated bounded state, fractional source-batch "
            "gate, P065 decoder/thresholds, 16-unit residual and 496 trainable parameters. Change "
            "training supervision only: for exit direction, supervise active transition ticks as "
            "negatives when they are farther than 3000 ms from every physical exit truth. No new "
            "runtime feature, parameter, scalar weight, identity or cross-camera correspondence."
        ),
        "protocol": PROTOCOL,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "selection_policy": (
            "Rank all safety-budget excess before recall deficit; among zero-regression "
            "states rank required handoff/arm recall before optional safety improvements."
        ),
        "technical_smoke": smoke,
        "clean_path_smoke": _clean_path_smoke(),
        "selector_smoke": _selector_smoke(),
        "ambiguity_evidence": {
            "path": str(AMBIGUITY_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(AMBIGUITY_EVIDENCE),
            "historical_broad_probe": ambiguity["historical_broad_probe"],
            "clean_path_probe": ambiguity["clean_path_probe"],
        },
        "pooling_alias_evidence": {
            "path": str(POOLING_ALIAS_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(POOLING_ALIAS_EVIDENCE),
            "collision_case": pooling_alias["collision_case"],
        },
        "pooling_prevalence_evidence": {
            "path": str(POOLING_PREVALENCE_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(POOLING_PREVALENCE_EVIDENCE),
            "inside_loss_channel": pooling_prevalence["inside_loss_channel"],
        },
        "dispersion_diagnostic_evidence": {
            "path": str(DISPERSION_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(DISPERSION_EVIDENCE),
            "selected_representation": dispersion_evidence["selected_representation"],
            "compact_candidates": dispersion_evidence["compact_candidates"],
        },
        "ambiguity_rejection_evidence": {
            "path": str(AMBIGUITY_REJECTION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(AMBIGUITY_REJECTION),
            "decision": ambiguity_rejection["decision"],
            "epoch_5": ambiguity_rejection["epoch_observations"]["epoch_5"],
        },
        "dispersion_rejection_evidence": {
            "path": str(DISPERSION_REJECTION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(DISPERSION_REJECTION),
            "decision": dispersion_rejection["decision"],
            "epoch_5": dispersion_rejection["epoch_observations"]["epoch_5"],
        },
        "newest_first_diagnostic_evidence": {
            "path": str(NEWEST_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(NEWEST_EVIDENCE),
            "historical_transition_population": newest_evidence["historical_transition_population"],
            "event_window_probe": newest_evidence["group_held_out_event_window_probe"],
            "causal_probe": newest_evidence["group_held_out_causal_probe"],
            "independent_recheck": newest_evidence.get("independent_recheck"),
        },
        "newest_first_rejection_evidence": {
            "path": str(NEWEST_REJECTION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(NEWEST_REJECTION),
            "decision": newest_rejection["decision"],
            "epoch_observations": newest_rejection["epoch_observations"],
        },
        "pair_relation_diagnostic_evidence": {
            "path": str(PAIR_RELATION_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(PAIR_RELATION_EVIDENCE),
            "population": pair_relation_evidence["population"],
            "relation_features": pair_relation_evidence["relation_features"],
            "probe": pair_relation_evidence["probe"],
        },
        "supervision_gap_evidence": {
            "path": str(SUPERVISION_GAP_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(SUPERVISION_GAP_EVIDENCE),
            "negative_rule": supervision_gap["negative_rule"],
            "transition_coverage": supervision_gap["transition_coverage"],
        },
        "supervision_preregistration": {
            "path": str(SUPERVISION_PREREGISTRATION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(SUPERVISION_PREREGISTRATION),
            "decision": supervision_preregistration["decision"],
            "intervention": supervision_preregistration["intervention"],
            "fresh_seed_family": supervision_preregistration["fresh_seed_family"],
        },
        "model_parity_evidence": {
            "path": str(MODEL_PARITY_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(MODEL_PARITY_EVIDENCE),
            "result": model_parity["result"],
        },
        "launch_condition_evidence": {
            "path": str(LAUNCH_CONDITION_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(LAUNCH_CONDITION_EVIDENCE),
            "decision": launch_condition["decision"],
            "eligibility": launch_condition["eligibility"],
        },
        "pair_relation_rejection_evidence": {
            "path": str(PAIR_RELATION_REJECTION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(PAIR_RELATION_REJECTION),
            "decision": pair_relation_rejection["decision"],
            "epoch_observations": pair_relation_rejection["epoch_observations"],
        },
        "full_batch_retirement_evidence": {
            "path": str(FULL_BATCH_RETIREMENT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(FULL_BATCH_RETIREMENT),
            "decision": full_batch_retirement["decision"],
            "seed_family": full_batch_retirement["seed_family"],
        },
        "selector_evidence": {
            "path": str(SELECTOR_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(SELECTOR_EVIDENCE),
        },
        "decoy_rejection_evidence": {
            "path": str(DECOY_REJECTION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(DECOY_REJECTION),
        },
        "seed_retirement_evidence": {
            "path": str(SEED_RETIREMENT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(SEED_RETIREMENT),
            "retired_seed_family": seed_retirement["retired_seed_family"],
            "decision": seed_retirement["decision"]
        },
        "build_failure_evidence": {
            "path": str(BUILD_FAILURE_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(BUILD_FAILURE_EVIDENCE),
            "retired_seed_family": build_failure["retired_seed_family"],
            "decision": build_failure["decision"],
            "generator_fix": build_failure["generator_fix"],
        },
        "environment_failure_evidence": {
            "path": str(ENV_FAILURE_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(ENV_FAILURE_EVIDENCE),
            "retired_seed_family": env_failure["retired_seed_family"],
            "decision": env_failure["decision"],
            "next_launch_environment_contract": env_failure["next_launch_environment_contract"],
        },
        "staging_failure_evidence": {
            "path": str(STAGING_FAILURE_EVIDENCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _portable_text_sha256(STAGING_FAILURE_EVIDENCE),
            "retired_seed_family": staging_failure["seed_family"],
            "decision": staging_failure["decision"],
            "next_action": staging_failure["next_action"],
        },
        "source_p065": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "source_hashes": _source_hashes(),
        "identity_policy": (
            "Numeric camera-local tracker IDs may route upstream lifecycle bookkeeping but "
            "their values are never learned, compared across cameras or exposed to this model."
        ),
        "if_validation_fails": (
            "Reject before independent dev and retire the 8901 family. Do not tune the 3000 ms "
            "negative rule, relation set, thresholds, horizon, supervision weight or residual "
            "capacity on consumed metrics."
        ),
        "if_validation_passes": (
            "Freeze the exact selected state before generating the untouched independent-dev split. "
            "If dev passes, freeze a fresh candidate-blind synthetic holdout before real replay."
        ),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": _portable_text_sha256(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["helper_sha256"] != _portable_text_sha256(Path(__file__)):
        raise RuntimeError("guaranteed-negative-supervision helper changed after freeze")
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("guaranteed-negative-supervision protocol changed after freeze")
    if frozen["source_hashes"] != _source_hashes():
        raise RuntimeError("guaranteed-negative-supervision source binding changed after freeze")
    if frozen["ambiguity_evidence"]["sha256"] != _portable_text_sha256(AMBIGUITY_EVIDENCE):
        raise RuntimeError("ambiguity evidence changed after freeze")
    if frozen["pooling_alias_evidence"]["sha256"] != _portable_text_sha256(POOLING_ALIAS_EVIDENCE):
        raise RuntimeError("pooling alias evidence changed after freeze")
    if frozen["pooling_prevalence_evidence"]["sha256"] != _portable_text_sha256(POOLING_PREVALENCE_EVIDENCE):
        raise RuntimeError("pooling prevalence evidence changed after freeze")
    if frozen["dispersion_diagnostic_evidence"]["sha256"] != _portable_text_sha256(DISPERSION_EVIDENCE):
        raise RuntimeError("dispersion diagnostic evidence changed after freeze")
    if frozen["ambiguity_rejection_evidence"]["sha256"] != _portable_text_sha256(AMBIGUITY_REJECTION):
        raise RuntimeError("8101 rejection evidence changed after freeze")
    if frozen["dispersion_rejection_evidence"]["sha256"] != _portable_text_sha256(DISPERSION_REJECTION):
        raise RuntimeError("8201 rejection evidence changed after freeze")
    if frozen["newest_first_diagnostic_evidence"]["sha256"] != _portable_text_sha256(NEWEST_EVIDENCE):
        raise RuntimeError("newest-first diagnostic evidence changed after freeze")
    if frozen["newest_first_rejection_evidence"]["sha256"] != _portable_text_sha256(NEWEST_REJECTION):
        raise RuntimeError("8501 rejection evidence changed after freeze")
    if frozen["pair_relation_diagnostic_evidence"]["sha256"] != _portable_text_sha256(PAIR_RELATION_EVIDENCE):
        raise RuntimeError("pair-relation diagnostic evidence changed after freeze")
    if frozen["supervision_gap_evidence"]["sha256"] != _portable_text_sha256(SUPERVISION_GAP_EVIDENCE):
        raise RuntimeError("supervision-gap evidence changed after freeze")
    if frozen["supervision_preregistration"]["sha256"] != _portable_text_sha256(SUPERVISION_PREREGISTRATION):
        raise RuntimeError("supervision preregistration changed after freeze")
    if frozen["model_parity_evidence"]["sha256"] != _portable_text_sha256(MODEL_PARITY_EVIDENCE):
        raise RuntimeError("model-parity invariant changed after freeze")
    if frozen["launch_condition_evidence"]["sha256"] != _portable_text_sha256(LAUNCH_CONDITION_EVIDENCE):
        raise RuntimeError("8901 launch-condition evidence changed after freeze")
    if frozen["pair_relation_rejection_evidence"]["sha256"] != _portable_text_sha256(PAIR_RELATION_REJECTION):
        raise RuntimeError("8801 rejection evidence changed after freeze")
    if frozen["full_batch_retirement_evidence"]["sha256"] != _portable_text_sha256(FULL_BATCH_RETIREMENT):
        raise RuntimeError("8301 retirement evidence changed after freeze")
    if frozen["selector_evidence"]["sha256"] != _portable_text_sha256(SELECTOR_EVIDENCE):
        raise RuntimeError("selector evidence changed after freeze")
    if frozen["decoy_rejection_evidence"]["sha256"] != _portable_text_sha256(DECOY_REJECTION):
        raise RuntimeError("7401 rejection evidence changed after freeze")
    if frozen["seed_retirement_evidence"]["sha256"] != _portable_text_sha256(SEED_RETIREMENT):
        raise RuntimeError("seed-retirement evidence changed after freeze")
    if frozen["build_failure_evidence"]["sha256"] != _portable_text_sha256(BUILD_FAILURE_EVIDENCE):
        raise RuntimeError("7601 build-failure evidence changed after freeze")
    if frozen["environment_failure_evidence"]["sha256"] != _portable_text_sha256(ENV_FAILURE_EVIDENCE):
        raise RuntimeError("7801 environment-failure evidence changed after freeze")
    if frozen["staging_failure_evidence"]["sha256"] != _portable_text_sha256(STAGING_FAILURE_EVIDENCE):
        raise RuntimeError("8401 staging-failure evidence changed after freeze")
    _model, _metadata, digest = parent._source_model()
    if frozen["source_p065"]["sha256"] != digest:
        raise RuntimeError("P065 changed after guaranteed-negative-supervision freeze")
    return frozen


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("guaranteed-negative-supervision fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("guaranteed-negative-supervision selection requires CUDA")
    device = torch.device("cuda")
    with parent.exclusive_heavy_job(
        ROOT, action="handoff-transition-guaranteed-negative-supervision-v1"
    ):
        _write_state("building_train")
        train_broad, train_gap, train_decoy, _train_patterns, train_gap_by_arm = _build_split(
            "train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train"],
        )
        _write_state(
            "building_validation",
            train_broad_worlds=len(train_broad),
            train_gap_worlds=len(train_gap),
            train_decoy_worlds=len(train_decoy),
        )
        val_broad, val_gap, val_decoy, _val_patterns, val_gap_by_arm = _build_split(
            "validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation"],
        )
        source, metadata, digest = parent._source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_all = [*train_broad, *train_gap, *train_decoy]
        val_all = [*val_broad, *val_gap, *val_decoy]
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
        probe_model = _candidate_model(source, int(PROTOCOL["model_seed"])).to(device).eval()
        train_decoy_transition = parent._decoy_transition_stats(
            probe_model, train_decoy, device=device
        )
        val_decoy_transition = parent._decoy_transition_stats(
            probe_model, val_decoy, device=device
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
            raise RuntimeError(f"train handoff positive outside-birth gate failed: {stats}")
        if int(stats["handoff_negative_outside_birth_worlds"]) > int(
            POPULATION_GATE["train_handoff_negative_outside_birth_worlds_max"]
        ):
            raise RuntimeError(f"train handoff negative outside-birth gate failed: {stats}")
        if int(stats["handoff_decoy_worlds"]) < int(POPULATION_GATE["train_decoy_worlds_min"]):
            raise RuntimeError(f"train handoff decoy population gate failed: {stats}")
        minimum_decoy_fraction = float(POPULATION_GATE["decoy_transition_world_fraction_min"])
        if float(train_decoy_transition["transition_world_fraction"]) < minimum_decoy_fraction:
            raise RuntimeError(f"train decoy transition gate failed: {train_decoy_transition}")
        if float(val_decoy_transition["transition_world_fraction"]) < minimum_decoy_fraction:
            raise RuntimeError(f"validation decoy transition gate failed: {val_decoy_transition}")

        validation_baseline = parent.base._eval_bundle(
            source.to(device),
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        validation_decoy_baseline = parent._eval_decoy(
            source.to(device),
            val_decoy,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        if parent.base._handoff_baseline_misses(validation_baseline) < int(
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
            train_decoy_transition=train_decoy_transition,
            validation_decoy_transition=val_decoy_transition,
        )
        model = _candidate_model(parent._source_model()[0], int(PROTOCOL["model_seed"]))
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
            selection_key_fn=lambda candidate: _budget_selection_key(
                candidate,
                val_broad,
                val_gap,
                val_gap_by_arm,
                val_decoy,
                baseline_bundle=validation_baseline,
                baseline_decoy=validation_decoy_baseline,
                contract=VALIDATION_GATE,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        validation_candidate = parent.base._eval_bundle(
            model,
            val_broad,
            val_gap,
            val_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        validation_decoy_candidate = parent._eval_decoy(
            model,
            val_decoy,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        selected_key = list(_budget_selection_key(
            model,
            val_broad,
            val_gap,
            val_gap_by_arm,
            val_decoy,
            baseline_bundle=validation_baseline,
            baseline_decoy=validation_decoy_baseline,
            contract=VALIDATION_GATE,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ))
        validation_gate = parent._gate(
            validation_baseline,
            validation_candidate,
            validation_decoy_baseline,
            validation_decoy_candidate,
            VALIDATION_GATE,
        )
        common = {
            "schema_version": 1,
            "kind": "passage_handoff_transition_guaranteed_negative_supervision_v1_result",
            "date": "2026-11-07",
            "adaptation_stats": stats,
            "train_handoff_positive_outside_birth_fraction": handoff_positive_fraction,
            "train_decoy_transition": train_decoy_transition,
            "validation_decoy_transition": val_decoy_transition,
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key,
            "validation_baseline": validation_baseline,
            "validation_candidate": validation_candidate,
            "validation_decoy_baseline": validation_decoy_baseline,
            "validation_decoy_candidate": validation_decoy_candidate,
            "validation_gate": validation_gate,
            "train_history": history,
            "supervision": {
                "broad": str(PROTOCOL["broad_supervision_policy"]),
                "handoff_gap": str(PROTOCOL["handoff_supervision_policy"]),
                "handoff_decoy": "negative event supervision plus source-preservation no-increase",
            },
            "ambiguity_gate_policy": str(PROTOCOL["ambiguity_gate_policy"]),
            "consumption_policy": str(PROTOCOL["consumption_policy"]),
            "dispersion_policy": str(PROTOCOL["dispersion_policy"]),
            "pair_relation_policy": str(PROTOCOL["pair_relation_policy"]),
            "guaranteed_negative_transition_supervision_policy": str(
                PROTOCOL["guaranteed_negative_transition_supervision_policy"]
            ),
            "selection_policy": str(PROTOCOL["selection_policy"]),
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "helper_sha256": _portable_text_sha256(Path(__file__)),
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
            _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
            return result

        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if name.startswith("transition_")
        }
        torch.save({
            "kind": "handoff_transition_guaranteed_negative_supervision_v1_selected_state",
            "source_p065_sha256": digest,
            "protocol": PROTOCOL,
            "selected_epoch": int(selected_epoch),
            "selected_validation_runtime_key": selected_key,
            "state_dict": state,
            "helper_sha256": _portable_text_sha256(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)

        _write_state(
            "building_independent_dev",
            selected_epoch=int(selected_epoch),
            selected_state_sha256=selected_sha,
        )
        dev_broad, dev_gap, dev_decoy, _dev_patterns, dev_gap_by_arm = _build_split(
            "independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
        )
        baseline = parent.base._eval_bundle(
            parent._source_model()[0].to(device),
            dev_broad,
            dev_gap,
            dev_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        baseline_decoy = parent._eval_decoy(
            parent._source_model()[0].to(device),
            dev_decoy,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        dev_decoy_transition = parent._decoy_transition_stats(model, dev_decoy, device=device)
        if float(dev_decoy_transition["transition_world_fraction"]) < minimum_decoy_fraction:
            raise RuntimeError(f"independent-dev decoy transition gate failed: {dev_decoy_transition}")
        if parent.base._handoff_baseline_misses(baseline) < int(
            POPULATION_GATE["dev_handoff_gap_misses_min"]
        ):
            raise RuntimeError(
                "independent dev handoff-gap baseline has insufficient misses: "
                f"{baseline['handoff_gap']['confusion']}"
            )
        candidate = parent.base._eval_bundle(
            model,
            dev_broad,
            dev_gap,
            dev_gap_by_arm,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        candidate_decoy = parent._eval_decoy(
            model,
            dev_decoy,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        acceptance = parent._gate(
            baseline,
            candidate,
            baseline_decoy,
            candidate_decoy,
            ACCEPTANCE,
        )
        if acceptance["pass"]:
            torch.save({
                "kind": "handoff_transition_guaranteed_negative_supervision_v1_branch",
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
            "independent_dev_decoy_baseline": baseline_decoy,
            "independent_dev_decoy_candidate": candidate_decoy,
            "independent_dev_decoy_transition": dev_decoy_transition,
            "synthetic_acceptance": acceptance,
            "branch": (
                None
                if not acceptance["pass"]
                else {
                    "path": str(BRANCH.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(BRANCH),
                }
            ),
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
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
        "validation_gate": result.get("validation_gate"),
        "synthetic_acceptance": result.get("synthetic_acceptance"),
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()








