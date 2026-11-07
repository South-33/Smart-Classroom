"""Fresh-seed ambiguity-gated anonymous handoff challenger for frozen P065.

This experiment keeps the rejected 7401 FIFO, geometry, supervision, pair-decoy
population and 384 trainable parameters unchanged. The only representation change
retains the original anonymous source-batch count for every FIFO age slot and
attenuates the transition residual when a destination birth consumes only part of
that batch. Epoch selection ranks safety-budget excess before required handoff
recall so a gate-feasible state cannot lose to an optional safety improvement.

No tracker-ID value, cross-camera correspondence, recognition identity, route
identity or ReID enters the learned representation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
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
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-v1-freeze-20261107.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-v1-result-20261107.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-v1-run-state-20261107.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/handoff-transition-ambiguity-gate-v1-selected-20261107.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/handoff-transition-ambiguity-gate-v1-branch-20261107.pt"
)

DEBUG_SEED = 2026127590
EXPERIMENT_PREFIX = "handoff-transition-ambiguity-gate-v1"
PROTOCOL = deepcopy(parent.PROTOCOL)
PROTOCOL.update({
    "train_seed": 2026128101,
    "validation_seed": 2026128102,
    "independent_dev_seed": 2026128103,
    "model_seed": 2026128104,
    "split_namespace": EXPERIMENT_PREFIX,
    "ambiguity_gate_policy": "partial_consumption_original_source_batch_fraction_v1",
    "selection_policy": "safety_budget_excess_then_required_recall_v1",
})
VALIDATION_GATE = dict(parent.VALIDATION_GATE)
ACCEPTANCE = dict(parent.ACCEPTANCE)
POPULATION_GATE = dict(parent.POPULATION_GATE)
SOURCE_PATHS = tuple(dict.fromkeys((
    *parent.SOURCE_PATHS,
    "pipeline/passage/experiment/handoff_transition_decoy_fifo/run.py",
    "pipeline/passage/benchmark/receipts/handoff-fifo-ambiguity-gate-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-selection-gate-consistency-audit-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-decoy-fifo-v1-early-stop-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-seed-retirement-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-7601-build-failure-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-ambiguity-gate-7801-env-failure-20261107.json",
)))


class HandoffAmbiguityGatedFifoDirectionalModel(
    parent.HandoffAgeFifoTransitionResidualDirectionalModel
):
    """7401 FIFO with deterministic attenuation for ambiguous partial consumption."""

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
            parent.GEOMETRY_FEATURES_PER_BUCKET,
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
        descriptor_dim = parent.GEOMETRY_FEATURES_PER_BUCKET - 1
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
            consumed = oldest_first_amount(pending_count, birth_count)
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
            token = torch.cat((
                matched_count[:, None],
                source_desc,
                current_birth[:, 1:],
                matched_age[:, None],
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
    model = HandoffAmbiguityGatedFifoDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"transition_input.weight", "transition_head.weight"}
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(
            f"unexpected ambiguity-gated FIFO load result: {loaded}"
        )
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
        "kind": "passage_handoff_transition_ambiguity_gate_v1_run_state",
        "date": "2026-11-07",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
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
        raise RuntimeError(f"ambiguity gate changed trainable parameters: {trainable}")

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
    single = torch.zeros(1, steps, parent.GEOMETRY_LIFECYCLE_DIM)
    multi = torch.zeros_like(single)
    full = torch.zeros_like(single)
    inside = live.CAMERA_ROLES.index("inside")
    outside = live.CAMERA_ROLES.index("outside")
    birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
    loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
    single_shaped = single.reshape(
        1, steps, len(live.CAMERA_ROLES), len(live.LIFECYCLE_EVENT_KINDS),
        parent.GEOMETRY_FEATURES_PER_BUCKET,
    )
    multi_shaped = multi.reshape_as(single_shaped)
    full_shaped = full.reshape_as(single_shaped)
    descriptor = torch.tensor([0.8, 0.1, 0.3, -0.2, 0.1, 0.4, 0.6, 0.3, 0.5])
    destination = torch.tensor([0.9, 0.1, 0.4, 0.2, 0.1, 0.7, 0.6, 0.3, 0.4])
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
    token_delta = float((single_token[:, 1] - multi_token[:, 1]).abs().max().item())
    one_gate = float(single_gate[0, 1].item())
    four_gate = float(multi_gate[0, 1].item())
    full_four_gate = float(full_gate[0, 1].item())

    torch.manual_seed(DEBUG_SEED + 1)
    with torch.no_grad():
        model.transition_input.weight.normal_(0.0, 0.03)
        model.transition_head.weight.normal_(0.0, 0.03)
    baseline = live.SceneCrossingDirectionalModel.forward(
        model, people, mask, camera, single
    )
    single_logits = model(people, mask, camera, single)
    multi_logits = model(people, mask, camera, multi)
    single_delta = (single_logits[..., 1, :] - baseline[..., 1, :])[0, 1]
    multi_delta = (multi_logits[..., 1, :] - baseline[..., 1, :])[0, 1]
    nonzero = single_delta.abs() > 1e-8
    ratios = (multi_delta[nonzero] / single_delta[nonzero]).abs()
    residual_ratio = float(ratios.mean().item()) if bool(nonzero.any()) else 0.0
    if (
        token_delta > 0.0
        or abs(one_gate - 1.0) > 1e-6
        or abs(four_gate - 0.25) > 1e-6
        or abs(full_four_gate - 1.0) > 1e-6
        or not bool(nonzero.any())
        or abs(residual_ratio - 0.25) > 1e-5
    ):
        raise RuntimeError(
            "ambiguity gate smoke failed "
            f"token={token_delta} one={one_gate} partial={four_gate} "
            f"full={full_four_gate} ratio={residual_ratio}"
        )
    return {
        **inherited,
        "alias_transition_token_max_abs_delta": token_delta,
        "clean_single_source_gate": one_gate,
        "partial_one_of_four_gate": four_gate,
        "full_four_source_gate": full_four_gate,
        "partial_residual_delta_ratio": residual_ratio,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "additional_trainable_parameters_vs_7401": 0,
    }


@torch.inference_mode()
def _clean_path_smoke() -> dict[str, Any]:
    source, _metadata, _digest = parent._source_model()
    model = _candidate_model(source, DEBUG_SEED).eval()
    gap_raw, _patterns, _by_arm = parent._build_gap(
        "handoff-transition-ambiguity-gate-v1-debug-gap",
        DEBUG_SEED + 101,
        2,
    )
    gap = [parent._with_geometry(example) for example in gap_raw]
    decoy, _patterns = parent._build_decoy(
        "handoff-transition-ambiguity-gate-v1-debug-decoy",
        DEBUG_SEED + 102,
        4,
    )

    def gate_stats(examples: Sequence[training.SceneCrossingExample]) -> dict[str, Any]:
        values: list[float] = []
        for example in examples:
            features, ambiguity = model._transition_features_and_ambiguity(
                example.lifecycle_events.unsqueeze(0),
                example.people.unsqueeze(0),
            )
            active = features[..., 0] > 1e-9
            values.extend(float(value) for value in ambiguity[active].tolist())
        return {
            "worlds": len(examples),
            "active_transitions": len(values),
            "gate_min": min(values) if values else None,
            "gate_max": max(values) if values else None,
            "subunit_gate_transitions": sum(value < 1.0 - 1e-6 for value in values),
        }

    gap_stats = gate_stats(gap)
    decoy_stats = gate_stats(decoy)
    if (
        int(gap_stats["active_transitions"]) < 1
        or int(decoy_stats["active_transitions"]) < 1
        or float(gap_stats["gate_min"] or 0.0) < 1.0 - 1e-6
        or float(decoy_stats["gate_min"] or 0.0) < 1.0 - 1e-6
    ):
        raise RuntimeError(
            f"ambiguity gate changed clean debug paths: gap={gap_stats} decoy={decoy_stats}"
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
        raise RuntimeError("ambiguity-gated handoff artifacts already exist")
    ambiguity = json.loads(AMBIGUITY_EVIDENCE.read_text(encoding="utf-8"))
    selector = json.loads(SELECTOR_EVIDENCE.read_text(encoding="utf-8"))
    rejection = json.loads(DECOY_REJECTION.read_text(encoding="utf-8"))
    seed_retirement = json.loads(SEED_RETIREMENT.read_text(encoding="utf-8"))
    build_failure = json.loads(BUILD_FAILURE_EVIDENCE.read_text(encoding="utf-8"))
    env_failure = json.loads(ENV_FAILURE_EVIDENCE.read_text(encoding="utf-8"))
    if ambiguity.get("reviewed_real_used") is not False:
        raise RuntimeError("ambiguity evidence unexpectedly used reviewed real")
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
    source, metadata, digest = parent._source_model()
    del source
    smoke = _technical_smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_transition_ambiguity_gate_v1_freeze",
        "date": "2026-11-07",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can deterministic partial-consumption attenuation remove the dense FIFO "
            "safety tradeoff while preserving sparse handoff recall?"
        ),
        "architecture": (
            "Exact 7401 3 s age-separated anonymous FIFO and 20D transition token with "
            "the same 384 trainable residual parameters. Retain each FIFO slot's original "
            "normalized source-batch count. Scale only the learned exit residual by "
            "min(1, matched_count/source_batch_count) after oldest-first consumption."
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
            "Reject before independent dev. Do not retune the consumed train/validation/model seeds. "
            "Close deterministic partial-consumption gating and move to a materially richer "
            "anonymous within-tick representation."
        ),
        "if_validation_passes": (
            "Freeze the exact selected state before generating the untouched independent-dev split. "
            "If dev passes, freeze a fresh candidate-blind synthetic holdout before real replay."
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
        raise RuntimeError("ambiguity-gated helper changed after freeze")
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("ambiguity-gated protocol changed after freeze")
    if frozen["source_hashes"] != _source_hashes():
        raise RuntimeError("ambiguity-gated source binding changed after freeze")
    if frozen["ambiguity_evidence"]["sha256"] != _portable_text_sha256(AMBIGUITY_EVIDENCE):
        raise RuntimeError("ambiguity evidence changed after freeze")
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
    _model, _metadata, digest = parent._source_model()
    if frozen["source_p065"]["sha256"] != digest:
        raise RuntimeError("P065 changed after ambiguity-gated freeze")
    return frozen


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("ambiguity-gated handoff fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("ambiguity-gated handoff selection requires CUDA")
    device = torch.device("cuda")
    with parent.exclusive_heavy_job(ROOT, action="handoff-transition-ambiguity-gate-v1"):
        _write_state("building_train")
        train_broad, train_gap, train_decoy, _train_patterns, train_gap_by_arm = parent._build_split(
            "train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train"],
            experiment_prefix=EXPERIMENT_PREFIX,
        )
        _write_state(
            "building_validation",
            train_broad_worlds=len(train_broad),
            train_gap_worlds=len(train_gap),
            train_decoy_worlds=len(train_decoy),
        )
        val_broad, val_gap, val_decoy, _val_patterns, val_gap_by_arm = parent._build_split(
            "validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation"],
            experiment_prefix=EXPERIMENT_PREFIX,
        )
        source, metadata, digest = parent._source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_all = [*train_broad, *train_gap, *train_decoy]
        val_all = [*val_broad, *val_gap, *val_decoy]
        train_fit, stats = parent._selective_training_examples(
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
            "kind": "passage_handoff_transition_ambiguity_gate_v1_result",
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
            "selection_policy": str(PROTOCOL["selection_policy"]),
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
            _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
            return result

        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if name.startswith("transition_")
        }
        torch.save({
            "kind": "handoff_transition_ambiguity_gate_v1_selected_state",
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
        dev_broad, dev_gap, dev_decoy, _dev_patterns, dev_gap_by_arm = parent._build_split(
            "independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
            experiment_prefix=EXPERIMENT_PREFIX,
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
                "kind": "handoff_transition_ambiguity_gate_v1_branch",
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
