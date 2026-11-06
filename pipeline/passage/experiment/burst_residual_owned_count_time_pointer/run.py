"""Fresh synthetic gate for count-first compressed additive Passage exits.

Every frozen P065 event remains exact. Inside each qualified burst, the learned
branch first predicts a bounded residual count from the compressed burst. It then
selects only real feature ticks for that many ordered exits, followed by one
active anonymous inside person slot at each selected tick. STOP is not part of
the frame-selection softmax. Tracker identity is not a model input.

Synthetic actor identity is attached only after the runtime-visible feature
stream exists and is used only to build offline train/dev targets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.burst_residual_owned_count_time_pointer import token_source as source
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
TRAINING_SOURCE = ROOT / "pipeline/passage/training/train.py"
QUALIFICATION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-anonymous-token-census-v1-20261104.json"
)
REJECTED_TIME_SET = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-time-set-pointer-information-v2-result-20261104.json"
)
STOP_DIAGNOSTIC = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-time-set-pointer-stop-collapse-diagnostic-20261104.json"
)
REJECTED_COUNT_POINTER = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-count-time-pointer-information-v2-result-20261104.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-owned-count-time-pointer-v1-freeze-20261106.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-owned-count-time-pointer-v1-routing-smoke-20261106.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-owned-count-time-pointer-v1-result-20261106.json"
)
V1_RESULT = RESULT
V2_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-owned-count-time-pointer-v2-result-20261106.json"
)
V3_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-owned-count-time-pointer-v3-result-20261106.json"
)
V4_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-owned-count-time-pointer-v4-result-20261106.json"
)
V5_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-owned-count-time-pointer-v5-result-20261106.json"
)
V1_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-count-time-pointer-v1-launch-abort-20261104.json"
)

TECHNICAL_SEED = 2026124990
PROTOCOL = {
    "train_seed": 2026124901,
    "dev_seed": 2026124902,
    "model_seed": 2026124903,
    "train_source_counts": {
        "multi_crossing": 144,
        "continuous_stream": 24,
        "local_multiplicity": 144,
        "handoff_robustness": 8,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "dev_source_counts": {
        "multi_crossing": 72,
        "continuous_stream": 24,
        "local_multiplicity": 72,
        "handoff_robustness": 8,
        "dense_crowd": 64,
        "tangential_edge_transfer": 16,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "max_residual_events_per_burst": 2,
    "time_dilations": [1, 2, 4, 8],
    "hidden_dim": 64,
    "slot_dim": 16,
    "max_time_steps_per_burst": 96,
    "epochs": 10,
    "batch_worlds": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "fit_fraction": 0.8,
}
V1_PROTOCOL = deepcopy(PROTOCOL)
VARIANT = "v1"
RETRY_PROVENANCE: dict[str, Any] | None = None


def _configure_variant(variant: str) -> None:
    """Select one frozen experiment namespace without forking the model code."""

    global VARIANT, FREEZE, SMOKE, RESULT, TECHNICAL_SEED, PROTOCOL, RETRY_PROVENANCE, POPULATION_GATE
    if variant == "v1":
        VARIANT = "v1"
        return
    if variant not in {"v2", "v3", "v4", "v5", "v6"}:
        raise ValueError(f"unsupported owned-pointer variant: {variant!r}")
    if not V1_RESULT.is_file():
        raise FileNotFoundError("V2 requires the completed V1 population-gate result")
    v1 = json.loads(V1_RESULT.read_text(encoding="utf-8"))
    if v1.get("failure_stage") != "frozen_train_dev_population_gate":
        raise RuntimeError("V2 is only authorized by the V1 population qualification failure")
    if (v1.get("dev_population") or {}).get("count2") != 1:
        raise RuntimeError("V1 count-2 population evidence changed")
    if "baseline_dev" in v1 or "candidate_dev" in v1:
        raise RuntimeError("V2 refuses to proceed if V1 independent dev was scored")

    PROTOCOL = deepcopy(V1_PROTOCOL)
    PROTOCOL["dev_source_counts"] = {
        key: int(value) * 2
        for key, value in V1_PROTOCOL["dev_source_counts"].items()
    }
    if variant == "v2":
        VARIANT = "v2"
        FREEZE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v2-freeze-20261106.json"
        )
        SMOKE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v2-routing-smoke-20261106.json"
        )
        RESULT = V2_RESULT
        TECHNICAL_SEED = 2026125090
        PROTOCOL.update({
            "train_seed": 2026125001,
            "dev_seed": 2026125002,
            "model_seed": 2026125003,
        })
        RETRY_PROVENANCE = {
            "reason": (
                "V1 was never scored on independent dev. Its fresh dev population "
                "contained one count-2 residual burst versus the predeclared minimum "
                "of two. V2 changes only fresh seeds and uniformly doubles every dev "
                "source count; architecture, train/validation counts, losses, selection, "
                "acceptance gates, decoder and runtime output stay exact."
            ),
            "v1_result": str(V1_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "v1_result_sha256": sha256_file(V1_RESULT),
            "v1_dev_scored": False,
            "v1_dev_count2": 1,
        }
        return

    if not V2_RESULT.is_file():
        raise FileNotFoundError("V3 requires the completed V2 split-gate result")
    v2 = json.loads(V2_RESULT.read_text(encoding="utf-8"))
    if v2.get("failure_stage") != "fit_validation_population_gate":
        raise RuntimeError("V3 is only authorized by the V2 split qualification failure")
    if v2.get("selected_epoch") is not None:
        raise RuntimeError("V3 refuses to proceed if V2 reached model selection")
    if "baseline_dev" in v2 or "candidate_dev" in v2:
        raise RuntimeError("V3 refuses to proceed if V2 independent dev was scored")
    if (v2.get("fit_population") or {}).get("count2") != 0:
        raise RuntimeError("V2 fit count-2 population evidence changed")
    if (v2.get("validation_population") or {}).get("count2") != 2:
        raise RuntimeError("V2 validation count-2 population evidence changed")

    PROTOCOL["split_policy"] = "pattern_hash_then_bidirectional_gate_preserving_rebalance"
    if variant == "v3":
        VARIANT = "v3"
        FREEZE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v3-freeze-20261106.json"
        )
        SMOKE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v3-routing-smoke-20261106.json"
        )
        RESULT = V3_RESULT
        TECHNICAL_SEED = 2026125190
        PROTOCOL.update({
            "train_seed": 2026125101,
            "dev_seed": 2026125102,
            "model_seed": 2026125103,
        })
        RETRY_PROVENANCE = {
            "reason": (
                "V2 stopped before learning because its pattern-hash split assigned both "
                "rare count-2 worlds to validation, leaving fit with zero. V3 changes only "
                "the synthetic fit/validation qualification split: after the exact V2 "
                "pattern-hash split, rows may move in either direction only when every "
                "opposite-partition population minimum remains satisfied. Model, losses, "
                "source counts, acceptance, decoder and runtime output stay exact."
            ),
            "v2_result": str(V2_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "v2_result_sha256": sha256_file(V2_RESULT),
            "v2_model_selection_reached": False,
            "v2_dev_scored": False,
            "v2_fit_count2": 0,
            "v2_validation_count2": 2,
        }
        return

    if not V3_RESULT.is_file():
        raise FileNotFoundError("V4 requires the completed V3 capacity-gate result")
    v3 = json.loads(V3_RESULT.read_text(encoding="utf-8"))
    if v3.get("failure_stage") != "frozen_train_population_gate":
        raise RuntimeError("V4 is only authorized by the V3 train-capacity qualification failure")
    if int((v3.get("train_population") or {}).get("overflow", 0)) != 1:
        raise RuntimeError("V3 residual-overflow population evidence changed")
    if v3.get("selected_epoch") is not None:
        raise RuntimeError("V4 refuses to proceed if V3 reached model selection")
    if "dev_population" in v3:
        raise RuntimeError("V4 refuses to proceed if V3 generated independent dev")

    if variant == "v4":
        VARIANT = "v4"
        FREEZE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v4-freeze-20261106.json"
        )
        SMOKE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v4-routing-smoke-20261106.json"
        )
        RESULT = V4_RESULT
        TECHNICAL_SEED = 2026125490
        PROTOCOL.update({
            "train_seed": 2026125201,
            "dev_seed": 2026125202,
            "model_seed": 2026125203,
            "max_residual_events_per_burst": 3,
        })
        POPULATION_GATE = dict(POPULATION_GATE)
        POPULATION_GATE.update({
            "train_count3_bursts_min": 1,
            "fit_count3_bursts_min": 1,
            "dev_count3_bursts_min": 1,
        })
        RETRY_PROVENANCE = {
            "reason": (
                "V3 stopped before learning because one fresh training burst contained "
                "more than the frozen two residual exits. V4 raises only residual-count "
                "capacity and ordered pointer slots from two to three, and requires at "
                "least one count-3 training/fit burst. Source populations, split policy, "
                "losses, selection, acceptance, decoder and original P065 events stay exact."
            ),
            "v3_result": str(V3_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "v3_result_sha256": sha256_file(V3_RESULT),
            "v3_train_overflow": 1,
            "v3_model_selection_reached": False,
            "v3_dev_generated": False,
        }
        return

    if not V4_RESULT.is_file():
        raise FileNotFoundError("V5 requires the completed V4 count-3 coverage result")
    v4 = json.loads(V4_RESULT.read_text(encoding="utf-8"))
    if v4.get("failure_stage") != "frozen_train_population_gate":
        raise RuntimeError("V5 is only authorized by the V4 count-3 training coverage failure")
    if int((v4.get("train_population") or {}).get("count3", -1)) != 0:
        raise RuntimeError("V4 count-3 training population evidence changed")
    if int((v4.get("train_population") or {}).get("overflow", -1)) != 0:
        raise RuntimeError("V4 three-slot overflow evidence changed")
    if v4.get("selected_epoch") is not None or "dev_population" in v4:
        raise RuntimeError("V5 refuses to proceed if V4 reached selection or dev generation")

    if variant == "v5":
        VARIANT = "v5"
        FREEZE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v5-freeze-20261106.json"
        )
        SMOKE = ROOT / (
            "pipeline/passage/benchmark/receipts/"
            "burst-residual-owned-count-time-pointer-v5-routing-smoke-20261106.json"
        )
        RESULT = V5_RESULT
        TECHNICAL_SEED = 2026125591
        PROTOCOL.update({
            "train_seed": 2026125301,
            "dev_seed": 2026125302,
            "model_seed": 2026125303,
            "max_residual_events_per_burst": 3,
            "targeted_count3_train": {
                "seed": 2026125304,
                "multi_crossing_pool": 2880,
                "pattern": "triple_exit_close",
                "target_rows": 4,
                "split": "burst-residual-owned-count-time-pointer-v5-count3-fit",
            },
        })
        POPULATION_GATE = dict(POPULATION_GATE)
        POPULATION_GATE.update({"fit_count3_bursts_min": 4})
        RETRY_PROVENANCE = {
            "reason": (
                "V4 proved three-slot capacity but its fresh ordinary training population "
                "contained zero count-3 residual bursts. V5 keeps the V4 model, losses, "
                "selection, acceptance and decoder exact. It mines four deterministic "
                "synthetic triple-exit-close rows using only frozen P065 residual truth and "
                "adds them to fit after the ordinary fit/validation split. Validation and "
                "broad dev remain ordinary, unmined populations."
            ),
            "v4_result": str(V4_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "v4_result_sha256": sha256_file(V4_RESULT),
            "v4_train_count3": 0,
            "v4_train_overflow": 0,
            "v4_model_selection_reached": False,
            "v4_dev_generated": False,
        }
        return

    if not V5_RESULT.is_file():
        raise FileNotFoundError("V6 requires the completed V5 sparse-count3 result")
    v5 = json.loads(V5_RESULT.read_text(encoding="utf-8"))
    if v5.get("failure_stage") != "targeted_count3_fit_acquisition":
        raise RuntimeError("V6 is only authorized by the V5 sparse count-3 acquisition failure")
    failure_message = str((v5.get("failure") or {}).get("message", ""))
    if "acquired=2 target=4 examined=480" not in failure_message:
        raise RuntimeError("V5 sparse count-3 acquisition evidence changed")
    if v5.get("selected_epoch") is not None or "dev_population" in v5:
        raise RuntimeError("V6 refuses to proceed if V5 reached selection or dev generation")

    VARIANT = "v6"
    FREEZE = ROOT / (
        "pipeline/passage/benchmark/receipts/"
        "burst-residual-owned-count-time-pointer-v6-freeze-20261106.json"
    )
    SMOKE = ROOT / (
        "pipeline/passage/benchmark/receipts/"
        "burst-residual-owned-count-time-pointer-v6-routing-smoke-20261106.json"
    )
    RESULT = ROOT / (
        "pipeline/passage/benchmark/receipts/"
        "burst-residual-owned-count-time-pointer-v6-result-20261106.json"
    )
    TECHNICAL_SEED = 2026125791
    PROTOCOL.update({
        "train_seed": 2026125701,
        "dev_seed": 2026125702,
        "model_seed": 2026125703,
        "max_residual_events_per_burst": 2,
        "overflow_policy": "exclude_from_residual_supervision_bound_by_positive_coverage",
    })
    POPULATION_GATE = dict(POPULATION_GATE)
    RETRY_PROVENANCE = {
        "reason": (
            "V5 found only two count-3 residual rows in 480 targeted triple-exit-close "
            "training candidates. The rare third residual is real but too sparse to justify "
            "making three-slot supervision a prerequisite for testing the proposal-owned "
            "pointer that already showed +3 validation TP with no FP/duplicate increase. "
            "V6 returns to two residual slots, keeps the repaired split and enlarged fresh "
            "dev, and treats >2 residual bursts as unrepresentable training examples. They "
            "remain in settled scoring; the existing 0.90 positive-coverage minimum bounds "
            "all excluded positives, including overflow. No threshold, loss, decoder, "
            "validation criterion, or acceptance gate is relaxed."
        ),
        "v5_result": str(V5_RESULT.relative_to(ROOT)).replace("\\", "/"),
        "v5_result_sha256": sha256_file(V5_RESULT),
        "v5_targeted_count3_acquired": 2,
        "v5_targeted_count3_examined": 480,
        "v5_model_selection_reached": False,
        "v5_dev_generated": False,
    }


def _assert_source_protocol() -> None:
    if list(source.SOURCE_FPS) != list(PROTOCOL["source_fps"]):
        raise RuntimeError("token-source FPS diverged from frozen protocol")
    if float(source.HISTORY_MS) != float(PROTOCOL["history_ms"]):
        raise RuntimeError("token-source history window diverged from frozen protocol")
    if float(source.WAIT_MS) != float(PROTOCOL["wait_ms"]):
        raise RuntimeError("token-source wait window diverged from frozen protocol")
POPULATION_GATE = {
    "train_zero_bursts_min": 60,
    "dev_zero_bursts_min": 40,
    "train_positive_bursts_min": 16,
    "dev_positive_bursts_min": 16,
    "train_count2_bursts_min": 2,
    "dev_count2_bursts_min": 2,
    "train_triple_close_positive_min": 8,
    "dev_triple_close_positive_min": 6,
    "train_handoff_zero_min": 4,
    "dev_handoff_zero_min": 4,
    "fit_zero_bursts_min": 35,
    "validation_zero_bursts_min": 8,
    "fit_positive_bursts_min": 10,
    "validation_positive_bursts_min": 2,
    "fit_count2_bursts_min": 1,
    "validation_count2_bursts_min": 1,
    "fit_triple_close_positive_min": 4,
    "validation_triple_close_positive_min": 1,
    "train_positive_coverage_min": 0.90,
    "dev_positive_coverage_min": 0.90,
    "max_time_steps_per_burst": 96,
    "overflow_bursts_max": 0,
}
ACCEPTANCE = {
    "triple_exit_close_tp_gain_min": 3,
    "triple_exit_close_fp_nonincrease": True,
    "triple_exit_close_duplicates_nonincrease": True,
    "triple_exit_close_wrong_direction_nonincrease": True,
    "multi_crossing_tp_gain_min": 3,
    "multi_crossing_fp_nonincrease": True,
    "multi_crossing_duplicates_nonincrease": True,
    "multi_crossing_wrong_direction_nonincrease": True,
    "local_multiplicity_fp_nonincrease": True,
    "local_multiplicity_fn_nonincrease": True,
    "local_multiplicity_duplicates_nonincrease": True,
    "local_multiplicity_wrong_direction_nonincrease": True,
    "local_double_exit_fp_nonincrease": True,
    "local_double_exit_fn_nonincrease": True,
    "local_double_exit_duplicates_nonincrease": True,
    "local_double_exit_wrong_direction_nonincrease": True,
    "overall_tp_gain_min": 3,
    "overall_fp_nonincrease": True,
    "overall_duplicates_nonincrease": True,
    "overall_wrong_direction_nonincrease": True,
    "dense_fp_nonincrease": True,
    "dense_fn_nonincrease": True,
    "dense_duplicates_nonincrease": True,
    "dense_wrong_direction_nonincrease": True,
    "continuous_fp_fn_nonincrease": True,
    "continuous_duplicates_nonincrease": True,
    "continuous_wrong_direction_nonincrease": True,
    "handoff_fp_fn_nonincrease": True,
    "handoff_duplicates_nonincrease": True,
    "handoff_wrong_direction_nonincrease": True,
    "tangential_fp_fn_nonincrease": True,
    "tangential_duplicates_nonincrease": True,
    "tangential_wrong_direction_nonincrease": True,
    "failure": (
        "Reject before runtime integration or holdout. Do not tune count, time "
        "or person losses, slot count, burst windows, family weights, person "
        "selection, post-filters, or consumed seeds on independent dev."
    ),
}

PROPOSAL_FEATURE_DIM = 3
PROPOSAL_COUNT_SCALE = 4.0
TIME_INPUT_DIM = live.JOINT_DIM + len(live.EVENT_LANES) + 2 + PROPOSAL_FEATURE_DIM


@dataclass(slots=True)
class BurstSample:
    time_features: torch.Tensor  # [S,TIME_INPUT_DIM]
    person_features: torch.Tensor  # [S,P,PERSON_EMBED_DIM]
    person_mask: torch.Tensor  # [S,P]
    timestamps_ms: torch.Tensor  # [S]
    time_targets: torch.Tensor  # [R], one real feature tick per residual exit
    person_targets: torch.Tensor  # [R], anonymous person slot at selected tick
    supervised: bool
    residual_count: int
    readout_ms: float
    p065_peak_count: int
    p065_peak_timestamps_ms: tuple[float, ...]


@dataclass(slots=True)
class WorldRow:
    world_id: str
    family: str
    pattern: str
    bursts: tuple[BurstSample, ...]
    overflow_bursts: int
    incomplete_positive_bursts: int
    example: training.SceneCrossingExample | None
    baseline_events: tuple[Any, ...] | None


class OwnedCountTimePointerModel(nn.Module):
    """Choose a bounded count, then real ticks, then anonymous person slots."""

    def __init__(self) -> None:
        super().__init__()
        hidden_dim = int(PROTOCOL["hidden_dim"])
        slot_dim = int(PROTOCOL["slot_dim"])
        self.input_project = nn.Sequential(
            nn.Linear(TIME_INPUT_DIM, hidden_dim),
            nn.ReLU(),
        )
        self.temporal = nn.ModuleList(
            live.CausalConvBlock(hidden_dim, int(dilation))
            for dilation in PROTOCOL["time_dilations"]
        )
        self.person_project = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM, hidden_dim),
            nn.ReLU(),
        )
        self.slot = nn.Embedding(
            int(PROTOCOL["max_residual_events_per_burst"]),
            slot_dim,
        )
        self.count_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, int(PROTOCOL["max_residual_events_per_burst"]) + 1),
        )
        # Safe epoch zero: predict no residual additions until training earns them.
        count_output = self.count_head[-1]
        nn.init.zeros_(count_output.weight)
        nn.init.zeros_(count_output.bias)
        with torch.no_grad():
            count_output.bias[0] = 1.0
        self.time_head = nn.Sequential(
            nn.Linear(hidden_dim * 4 + slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.person_head = nn.Sequential(
            nn.Linear(hidden_dim * 5 + slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode(
        self,
        burst: BurstSample,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = self.input_project(burst.time_features.to(device))
        sequence = values.transpose(0, 1).unsqueeze(0)
        for block in self.temporal:
            sequence = block(sequence)
        states = sequence[0].transpose(0, 1)
        return states, states.mean(dim=0), states.max(dim=0).values

    def _previous_state(
        self,
        states: torch.Tensor,
        selected_pairs: Sequence[tuple[int, int]],
    ) -> torch.Tensor:
        if not selected_pairs:
            return torch.zeros_like(states[0])
        indices = sorted({int(time_index) for time_index, _person in selected_pairs})
        return states[indices].mean(dim=0)

    def count_logits(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        states, mean, maximum = encoded
        return self.count_head(torch.cat((mean, maximum, states[-1])))

    def time_logits(
        self,
        burst: BurstSample,
        encoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        slot_index: int,
        *,
        selected_pairs: Sequence[tuple[int, int]] = (),
    ) -> torch.Tensor:
        states, mean, maximum = encoded
        slot = self.slot(torch.tensor(slot_index, dtype=torch.long, device=states.device))
        previous = self._previous_state(states, selected_pairs)
        values = torch.stack([
            self.time_head(torch.cat((state, mean, maximum, previous, slot))).squeeze(-1)
            for state in states
        ])
        available = burst.person_mask.to(states.device).clone()
        for time_index, person_index in selected_pairs:
            if 0 <= int(time_index) < len(available) and 0 <= int(person_index) < available.shape[1]:
                available[int(time_index), int(person_index)] = False
        values = values.masked_fill(~available.any(dim=1), -1e9)
        return values

    def person_logits(
        self,
        burst: BurstSample,
        encoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        time_index: int,
        slot_index: int,
        *,
        selected_pairs: Sequence[tuple[int, int]] = (),
    ) -> torch.Tensor:
        states, mean, maximum = encoded
        time_index = int(time_index)
        time_state = states[time_index]
        previous = self._previous_state(states, selected_pairs)
        slot = self.slot(torch.tensor(slot_index, dtype=torch.long, device=states.device))
        people = self.person_project(burst.person_features[time_index].to(states.device))
        logits = torch.stack([
            self.person_head(torch.cat((person, time_state, mean, maximum, previous, slot))).squeeze(-1)
            for person in people
        ])
        available = burst.person_mask[time_index].to(states.device).clone()
        for selected_time, selected_person in selected_pairs:
            if int(selected_time) == time_index and 0 <= int(selected_person) < len(available):
                available[int(selected_person)] = False
        return logits.masked_fill(~available, -1e9)


def _proposal_features(
    timestamps_ms: torch.Tensor,
    proposal_peaks: Sequence[Mapping[str, Any]],
    *,
    normalizer_ms: float,
) -> torch.Tensor:
    """Encode causal P065 decoded exit proposals, never future settlement."""
    count = len(proposal_peaks)
    count_value = min(1.0, float(count) / float(PROPOSAL_COUNT_SCALE))
    result = torch.empty((len(timestamps_ms), PROPOSAL_FEATURE_DIM), dtype=torch.float32)
    result[:, 0] = count_value
    if not proposal_peaks:
        result[:, 1] = 0.0
        result[:, 2] = 1.0
        return result
    proposal_times = torch.tensor(
        [float(peak["evidence_ms"]) for peak in proposal_peaks], dtype=torch.float64
    )
    distances = (timestamps_ms.to(torch.float64)[:, None] - proposal_times[None, :]).abs()
    nearest = distances.min(dim=1).values
    result[:, 1] = 0.0
    for proposal_index in range(len(proposal_times)):
        tick = int(distances[:, proposal_index].argmin().item())
        result[tick, 1] = 1.0
    result[:, 2] = (nearest / max(1.0, float(normalizer_ms))).clamp(0.0, 1.0).to(torch.float32)
    return result


@torch.no_grad()
def _prepare_world(
    base: live.SceneCrossingDirectionalModel,
    world: source.TokenWorld,
    *,
    retain_example: bool,
) -> WorldRow:
    example = source._example(world)
    base = base.cpu().eval()
    logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0].cpu()
    thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
    baseline_events = tuple(training._events_for_logits(
        example, logits, thresholds=thresholds, peak_prominence=prominence,
    ))
    exit_truths = [truth for truth in example.truth_events if truth.direction == "exit"]
    observable_exit_truths = [
        truth for truth in exit_truths if truth.key in example.observable_event_keys
    ]
    exit_events = [event for event in baseline_events if event.direction == "exit"]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        observable_exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(observable_exit_truths[index].key for index in matched_truth)
    encoded_people = base.exit_expert.person(example.people.unsqueeze(0))[0].cpu()
    hidden = base.exit_expert._forward_hidden(
        example.people.unsqueeze(0),
        example.people_mask.unsqueeze(0),
        example.camera_meta.unsqueeze(0),
    )[0].cpu()
    exit_logits = logits[:, live.DIRECTIONS.index("exit"), :]
    peaks = source._decoded_exit_peaks(
        example, logits, thresholds=thresholds, peak_prominence=prominence,
    )
    inside_index = live.CAMERA_ROLES.index("inside")
    bursts: list[BurstSample] = []
    overflow = 0
    incomplete = 0
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    for burst in source._bursts(peaks):
        start_ms = float(burst["left_ms"])
        end_ms = float(burst["right_ms"])
        readout_ms = float(burst["readout_ms"])
        physical = [
            truth for truth in exit_truths
            if start_ms < float(truth.timestamp_ms) <= end_ms + 1e-9
        ]
        observable = all(truth.key in example.observable_event_keys for truth in physical)
        residual = sorted(
            (
                truth for truth in physical
                if truth.key in example.observable_event_keys and truth.key not in matched_keys
            ),
            key=lambda truth: float(truth.timestamp_ms),
        )
        overflow += int(
            observable and len(residual) > int(PROTOCOL["max_residual_events_per_burst"])
        )
        time_indices = (((world.timestamps_ms >= start_ms - 1e-9) &
                         (world.timestamps_ms <= readout_ms + 1e-9))
                        .nonzero(as_tuple=False).flatten().tolist())
        if not time_indices:
            continue
        timestamps = world.timestamps_ms[time_indices].cpu()
        relative = torch.tensor([
            (
                (float(world.timestamps_ms[index]) - start_ms) / normalizer,
                (readout_ms - float(world.timestamps_ms[index])) / normalizer,
            )
            for index in time_indices
        ], dtype=torch.float32)
        causal_peaks = [
            peak for peak in peaks
            if start_ms < float(peak["evidence_ms"]) <= end_ms + 1e-9
            and float(peak["decision_ms"]) <= readout_ms + 1e-9
        ]
        proposal = _proposal_features(
            timestamps, causal_peaks, normalizer_ms=normalizer
        )
        time_features = torch.cat(
            (hidden[time_indices], exit_logits[time_indices], relative, proposal), dim=-1
        ).cpu()
        if time_features.shape[-1] != TIME_INPUT_DIM:
            raise RuntimeError("owned pointer time feature dimension drifted")
        person_features = encoded_people[time_indices, inside_index].cpu()
        person_mask = example.people_mask[time_indices, inside_index].cpu()
        target_pairs: list[tuple[int, int]] = []
        complete = True
        for truth in residual:
            actor = str(truth.actor_id)
            candidates: list[tuple[float, int, int]] = []
            for local_time, world_time in enumerate(time_indices):
                for person_index in range(live.MAX_PEOPLE):
                    label_index = int(world.token_label_indices[int(world_time), inside_index, person_index].item())
                    if label_index < 0:
                        continue
                    if source._sources(world.scorer_labels[label_index]) != (actor,):
                        continue
                    error = abs(float(world.timestamps_ms[int(world_time)]) - float(truth.timestamp_ms))
                    candidates.append((error, local_time, person_index))
            if not candidates:
                complete = False
                break
            error, local_time, person_index = min(candidates)
            if error > DEFAULT_EVENT_ASSOCIATION_MS + 1e-9:
                complete = False
                break
            target_pairs.append((int(local_time), int(person_index)))
        if len(set(target_pairs)) != len(target_pairs):
            complete = False
        supervised = bool(
            observable
            and len(residual) <= int(PROTOCOL["max_residual_events_per_burst"])
            and (not residual or complete)
        )
        incomplete += int(observable and bool(residual) and not supervised)
        max_slots = int(PROTOCOL["max_residual_events_per_burst"])
        time_targets = [pair[0] for pair in target_pairs[:max_slots]]
        person_targets = [pair[1] for pair in target_pairs[:max_slots]]
        bursts.append(BurstSample(
            time_features=time_features,
            person_features=person_features,
            person_mask=person_mask,
            timestamps_ms=timestamps,
            time_targets=torch.tensor(time_targets, dtype=torch.long),
            person_targets=torch.tensor(person_targets, dtype=torch.long),
            supervised=supervised,
            residual_count=len(residual),
            readout_ms=readout_ms,
            p065_peak_count=len(causal_peaks),
            p065_peak_timestamps_ms=tuple(float(peak["evidence_ms"]) for peak in causal_peaks),
        ))
    return WorldRow(
        world_id=world.world_id,
        family=world.family,
        pattern=world.pattern,
        bursts=tuple(bursts),
        overflow_bursts=int(overflow),
        incomplete_positive_bursts=int(incomplete),
        example=example if retain_example else None,
        baseline_events=baseline_events if retain_example else None,
    )


def _build(
    prefix: str,
    *,
    base: live.SceneCrossingDirectionalModel,
    retain_example: bool,
    prove_feature_parity: bool = False,
) -> tuple[list[WorldRow], dict[str, int]]:
    counts = PROTOCOL[f"{prefix}_source_counts"]
    items, pattern_population = source._selected_items(
        seed=int(PROTOCOL[f"{prefix}_seed"]), counts=counts,
    )
    rows = []
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        world = source._token_world_for_item(
            item, prove_feature_parity=(prove_feature_parity and index == 1),
        )
        rows.append(_prepare_world(base, world, retain_example=retain_example))
        if index % 8 == 0 or index == len(items):
            print(json.dumps({
                "phase": f"owned_count_time_pointer_{prefix}_build",
                "completed": index,
                "total": len(items),
                "seconds": round(time.perf_counter() - started, 3),
            }), flush=True)
    return rows, pattern_population


def _build_targeted_count3_fit(
    *,
    base: live.SceneCrossingDirectionalModel,
) -> tuple[list[WorldRow], dict[str, Any]]:
    """Mine synthetic count-3 rows for fit only; never touch validation/dev."""

    if VARIANT != "v5":
        return [], {"enabled": False}
    targeted = PROTOCOL["targeted_count3_train"]
    pool_counts = {key: 0 for key in PROTOCOL["train_source_counts"]}
    pool_counts["multi_crossing"] = int(targeted["multi_crossing_pool"])
    pool_items, pool_patterns = source._selected_items(
        seed=int(targeted["seed"]),
        counts=pool_counts,
        split=str(targeted["split"]),
    )
    target_pattern = str(targeted["pattern"])
    target_rows = int(targeted["target_rows"])
    acquired: list[WorldRow] = []
    selected_hashes: list[str] = []
    examined = 0
    started = time.perf_counter()
    for item in pool_items:
        if str(getattr(item.world, "pattern", "unknown")) != target_pattern:
            continue
        examined += 1
        world = source._token_world_for_item(item, prove_feature_parity=False)
        row = _prepare_world(base, world, retain_example=False)
        count3 = sum(
            int(burst.supervised and int(burst.residual_count) == 3)
            for burst in row.bursts
        )
        if count3 > 0 and int(row.overflow_bursts) == 0:
            acquired.append(row)
            selected_hashes.append(hashlib.sha256(row.world_id.encode()).hexdigest())
            if len(acquired) >= target_rows:
                break
        if examined % 16 == 0:
            print(json.dumps({
                "phase": "owned_count_time_pointer_fit_count3_acquisition",
                "examined": examined,
                "acquired": len(acquired),
                "target": target_rows,
                "seconds": round(time.perf_counter() - started, 3),
            }), flush=True)
    if len(acquired) != target_rows:
        raise RuntimeError(
            "owned count-time pointer targeted count-3 acquisition failed: "
            f"acquired={len(acquired)} target={target_rows} examined={examined}"
        )
    population = _population(acquired)
    if int(population["count3"]) < target_rows or int(population["overflow"]) != 0:
        raise RuntimeError(
            "owned count-time pointer targeted count-3 rows failed capacity qualification"
        )
    diagnostic = {
        "enabled": True,
        "seed": int(targeted["seed"]),
        "split": str(targeted["split"]),
        "target_pattern": target_pattern,
        "pool_multi_crossing": int(targeted["multi_crossing_pool"]),
        "pool_pattern_population": pool_patterns,
        "examined_target_pattern_rows": examined,
        "selected_rows": len(acquired),
        "selected_world_id_sha256": selected_hashes,
        "population": population,
    }
    print(json.dumps({
        "phase": "owned_count_time_pointer_fit_count3_acquisition_complete",
        "examined": examined,
        "acquired": len(acquired),
        "count3": int(population["count3"]),
        "seconds": round(time.perf_counter() - started, 3),
    }), flush=True)
    return acquired, diagnostic

def _population(rows: Sequence[WorldRow]) -> dict[str, Any]:
    counts = {
        "supervised": 0,
        "zero": 0,
        "positive": 0,
        "count2": 0,
        "count3": 0,
        "overflow": sum(row.overflow_bursts for row in rows),
        "incomplete_positive": sum(
            row.incomplete_positive_bursts for row in rows
        ),
    }
    by_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"supervised": 0, "zero": 0, "positive": 0, "count2": 0, "count3": 0}
    )
    by_pattern: dict[str, dict[str, int]] = defaultdict(
        lambda: {"supervised": 0, "zero": 0, "positive": 0, "count2": 0, "count3": 0}
    )
    for row in rows:
        for burst in row.bursts:
            if not burst.supervised:
                continue
            residual = int(burst.residual_count)
            counts["supervised"] += 1
            counts["zero"] += int(residual == 0)
            counts["positive"] += int(residual > 0)
            counts["count2"] += int(residual == 2)
            counts["count3"] += int(residual == 3)
            for group in (
                by_family[row.family],
                by_pattern[row.pattern],
            ):
                group["supervised"] += 1
                group["zero"] += int(residual == 0)
                group["positive"] += int(residual > 0)
                group["count2"] += int(residual == 2)
                group["count3"] += int(residual == 3)
    positive_total = int(counts["positive"]) + int(counts["incomplete_positive"])
    max_time_steps = max(
        (len(burst.timestamps_ms) for row in rows for burst in row.bursts),
        default=0,
    )
    return {
        **{key: int(value) for key, value in counts.items()},
        "max_time_steps": int(max_time_steps),
        "positive_coverage": (
            float(counts["positive"]) / float(positive_total)
            if positive_total
            else None
        ),
        "worlds": len(rows),
        "by_family": {
            key: dict(value)
            for key, value in sorted(by_family.items())
        },
        "by_pattern": {
            key: dict(value)
            for key, value in sorted(by_pattern.items())
        },
    }


def _require_population(
    train: Mapping[str, Any],
    dev: Mapping[str, Any],
) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "dev_zero": int(dev["zero"])
        >= int(POPULATION_GATE["dev_zero_bursts_min"]),
        "train_positive": int(train["positive"])
        >= int(POPULATION_GATE["train_positive_bursts_min"]),
        "dev_positive": int(dev["positive"])
        >= int(POPULATION_GATE["dev_positive_bursts_min"]),
        "train_positive_coverage": float(train.get("positive_coverage") or 0.0)
        >= float(POPULATION_GATE["train_positive_coverage_min"]),
        "dev_positive_coverage": float(dev.get("positive_coverage") or 0.0)
        >= float(POPULATION_GATE["dev_positive_coverage_min"]),
        "train_count2": int(train["count2"])
        >= int(POPULATION_GATE["train_count2_bursts_min"]),
        "dev_count2": int(dev["count2"])
        >= int(POPULATION_GATE["dev_count2_bursts_min"]),
        "train_triple": int(
            train["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["train_triple_close_positive_min"]),
        "dev_triple": int(
            dev["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["dev_triple_close_positive_min"]),
        "train_handoff_zero": int(
            train["by_family"].get("handoff_robustness", {}).get(
                "zero",
                0,
            )
        )
        >= int(POPULATION_GATE["train_handoff_zero_min"]),
        "dev_handoff_zero": int(
            dev["by_family"].get("handoff_robustness", {}).get(
                "zero",
                0,
            )
        )
        >= int(POPULATION_GATE["dev_handoff_zero_min"]),
        "train_time_steps": int(train["max_time_steps"])
        <= int(POPULATION_GATE["max_time_steps_per_burst"]),
        "dev_time_steps": int(dev["max_time_steps"])
        <= int(POPULATION_GATE["max_time_steps_per_burst"]),
    }
    if PROTOCOL.get("overflow_policy") != "exclude_from_residual_supervision_bound_by_positive_coverage":
        checks["overflow"] = int(train["overflow"]) + int(dev["overflow"]) <= int(
            POPULATION_GATE["overflow_bursts_max"]
        )
    else:
        checks["train_overflow_accounted_as_incomplete"] = int(
            train["incomplete_positive"]
        ) >= int(train["overflow"])
        checks["dev_overflow_accounted_as_incomplete"] = int(
            dev["incomplete_positive"]
        ) >= int(dev["overflow"])
    if "train_count3_bursts_min" in POPULATION_GATE:
        checks["train_count3"] = int(train["count3"]) >= int(
            POPULATION_GATE["train_count3_bursts_min"]
        )
    if "dev_count3_bursts_min" in POPULATION_GATE:
        checks["dev_count3"] = int(dev["count3"]) >= int(
            POPULATION_GATE["dev_count3_bursts_min"]
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"owned count-time pointer population gate failed: {failed}; "
            f"train={dict(train)} dev={dict(dev)}"
        )


def _require_train_population(train: Mapping[str, Any]) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "train_positive": int(train["positive"])
        >= int(POPULATION_GATE["train_positive_bursts_min"]),
        "train_positive_coverage": float(train.get("positive_coverage") or 0.0)
        >= float(POPULATION_GATE["train_positive_coverage_min"]),
        "train_count2": int(train["count2"])
        >= int(POPULATION_GATE["train_count2_bursts_min"]),
        "train_triple": int(
            train["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["train_triple_close_positive_min"]),
        "train_handoff_zero": int(
            train["by_family"].get("handoff_robustness", {}).get(
                "zero",
                0,
            )
        )
        >= int(POPULATION_GATE["train_handoff_zero_min"]),
        "train_time_steps": int(train["max_time_steps"])
        <= int(POPULATION_GATE["max_time_steps_per_burst"]),
    }
    if PROTOCOL.get("overflow_policy") != "exclude_from_residual_supervision_bound_by_positive_coverage":
        checks["overflow"] = int(train["overflow"]) <= int(
            POPULATION_GATE["overflow_bursts_max"]
        )
    else:
        checks["train_overflow_accounted_as_incomplete"] = int(
            train["incomplete_positive"]
        ) >= int(train["overflow"])
    if "train_count3_bursts_min" in POPULATION_GATE:
        checks["train_count3"] = int(train["count3"]) >= int(
            POPULATION_GATE["train_count3_bursts_min"]
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"owned count-time pointer train population gate failed: {failed}; "
            f"train={dict(train)}"
        )


def _world_stats(row: WorldRow) -> dict[str, int]:
    supervised = [burst for burst in row.bursts if burst.supervised]
    return {
        "zero": sum(int(burst.residual_count == 0) for burst in supervised),
        "positive": sum(
            int(burst.residual_count > 0) for burst in supervised
        ),
        "count2": sum(
            int(burst.residual_count == 2) for burst in supervised
        ),
        "count3": sum(
            int(burst.residual_count == 3) for burst in supervised
        ),
        "triple": sum(
            int(
                row.pattern == "triple_exit_close"
                and burst.residual_count > 0
            )
            for burst in supervised
        ),
    }


def _partition_stat(rows: Sequence[WorldRow], key: str) -> int:
    return sum(_world_stats(row)[key] for row in rows)


def _split_fit_validation(
    rows: Sequence[WorldRow],
) -> tuple[list[WorldRow], list[WorldRow]]:
    eligible = [
        row
        for row in rows
        if any(burst.supervised for burst in row.bursts)
    ]
    groups: dict[tuple[str, str], list[WorldRow]] = defaultdict(list)
    for row in eligible:
        groups[(row.family, row.pattern)].append(row)
    fit: list[WorldRow] = []
    validation: list[WorldRow] = []
    validation_fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(
                row.world_id.encode()
            ).hexdigest(),
        )
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        count = max(
            1,
            min(
                len(ordered) - 1,
                int(round(len(ordered) * validation_fraction)),
            ),
        )
        validation.extend(ordered[:count])
        fit.extend(ordered[count:])

    requirements = (
        (
            "zero",
            int(POPULATION_GATE["validation_zero_bursts_min"]),
            int(POPULATION_GATE["fit_zero_bursts_min"]),
        ),
        (
            "positive",
            int(POPULATION_GATE["validation_positive_bursts_min"]),
            int(POPULATION_GATE["fit_positive_bursts_min"]),
        ),
        (
            "count2",
            int(POPULATION_GATE["validation_count2_bursts_min"]),
            int(POPULATION_GATE["fit_count2_bursts_min"]),
        ),
        (
            "triple",
            int(
                POPULATION_GATE[
                    "validation_triple_close_positive_min"
                ]
            ),
            int(POPULATION_GATE["fit_triple_close_positive_min"]),
        ),
    )
    if "fit_count3_bursts_min" in POPULATION_GATE and VARIANT != "v5":
        requirements = (*requirements, (
            "count3",
            0,
            int(POPULATION_GATE["fit_count3_bursts_min"]),
        ))
    for metric, validation_min, fit_min in requirements:
        while _partition_stat(validation, metric) < validation_min:
            fit_total = _partition_stat(fit, metric)
            candidates = []
            for index, row in enumerate(fit):
                value = _world_stats(row)[metric]
                if value <= 0 or fit_total - value < fit_min:
                    continue
                candidates.append(
                    (
                        hashlib.sha256(
                            row.world_id.encode()
                        ).hexdigest(),
                        index,
                    )
                )
            if not candidates:
                break
            move_index = min(candidates)[1]
            validation.append(fit.pop(move_index))

    if VARIANT in {"v3", "v4", "v5", "v6"}:
        # V1/V2 only repaired validation deficits.  With rare count-2 worlds that
        # can leave fit below its own frozen minimum.  Repair fit symmetrically,
        # but never by violating any validation minimum.  This is population
        # qualification only; it does not inspect model scores or dev outcomes.
        minimums = {
            metric: (validation_min, fit_min)
            for metric, validation_min, fit_min in requirements
        }
        for metric, (_, fit_min) in minimums.items():
            while _partition_stat(fit, metric) < fit_min:
                validation_totals = {
                    key: _partition_stat(validation, key)
                    for key in minimums
                }
                candidates = []
                for index, row in enumerate(validation):
                    stats = _world_stats(row)
                    if stats[metric] <= 0:
                        continue
                    safe = True
                    for key, (validation_min, _) in minimums.items():
                        if validation_totals[key] - stats[key] < validation_min:
                            safe = False
                            break
                    if not safe:
                        continue
                    candidates.append(
                        (
                            hashlib.sha256(row.world_id.encode()).hexdigest(),
                            index,
                        )
                    )
                if not candidates:
                    break
                move_index = min(candidates)[1]
                fit.append(validation.pop(move_index))
    if not fit or not validation:
        raise RuntimeError("owned count-time pointer split produced empty partition")
    return fit, validation


def _require_fit_validation(
    fit: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> None:
    checks = {
        "fit_zero": int(fit["zero"])
        >= int(POPULATION_GATE["fit_zero_bursts_min"]),
        "validation_zero": int(validation["zero"])
        >= int(POPULATION_GATE["validation_zero_bursts_min"]),
        "fit_positive": int(fit["positive"])
        >= int(POPULATION_GATE["fit_positive_bursts_min"]),
        "validation_positive": int(validation["positive"])
        >= int(POPULATION_GATE["validation_positive_bursts_min"]),
        "fit_count2": int(fit["count2"])
        >= int(POPULATION_GATE["fit_count2_bursts_min"]),
        "validation_count2": int(validation["count2"])
        >= int(POPULATION_GATE["validation_count2_bursts_min"]),
        "fit_triple": int(
            fit["by_pattern"].get("triple_exit_close", {}).get(
                "positive",
                0,
            )
        )
        >= int(POPULATION_GATE["fit_triple_close_positive_min"]),
        "validation_triple": int(
            validation["by_pattern"].get(
                "triple_exit_close",
                {},
            ).get("positive", 0)
        )
        >= int(
            POPULATION_GATE[
                "validation_triple_close_positive_min"
            ]
        ),
        "fit_time_steps": int(fit["max_time_steps"])
        <= int(POPULATION_GATE["max_time_steps_per_burst"]),
        "validation_time_steps": int(validation["max_time_steps"])
        <= int(POPULATION_GATE["max_time_steps_per_burst"]),
    }
    if "fit_count3_bursts_min" in POPULATION_GATE:
        checks["fit_count3"] = int(fit["count3"]) >= int(
            POPULATION_GATE["fit_count3_bursts_min"]
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"owned count-time pointer fit/validation gate failed: {failed}; "
            f"fit={dict(fit)} validation={dict(validation)}"
        )



def _loss(
    model: OwnedCountTimePointerModel,
    rows: Sequence[WorldRow],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, float, float, float, int]:
    count_losses: list[torch.Tensor] = []
    time_losses: list[torch.Tensor] = []
    person_losses: list[torch.Tensor] = []
    supervised_bursts = 0
    for row in rows:
        for burst in row.bursts:
            if not burst.supervised:
                continue
            supervised_bursts += 1
            encoded = model.encode(burst, device)
            count_target = int(burst.residual_count)
            if not 0 <= count_target <= int(PROTOCOL["max_residual_events_per_burst"]):
                raise RuntimeError("owned count-time pointer received out-of-range residual count")
            count_losses.append(
                F.cross_entropy(
                    model.count_logits(encoded).reshape(1, -1),
                    torch.tensor([count_target], dtype=torch.long, device=device),
                )
            )
            selected_pairs: list[tuple[int, int]] = []
            if len(burst.time_targets) != count_target or len(burst.person_targets) != count_target:
                raise RuntimeError("owned count-time pointer target count diverged from residual count")
            for slot_index in range(count_target):
                logits = model.time_logits(
                    burst,
                    encoded,
                    slot_index,
                    selected_pairs=selected_pairs,
                )
                time_target = int(burst.time_targets[slot_index])
                ce = F.cross_entropy(
                    logits.reshape(1, -1),
                    torch.tensor([time_target], dtype=torch.long, device=device),
                )
                time_losses.append(ce)
                person_logits = model.person_logits(
                    burst,
                    encoded,
                    time_target,
                    slot_index,
                    selected_pairs=selected_pairs,
                )
                person_target = int(burst.person_targets[slot_index])
                person_losses.append(
                    F.cross_entropy(
                        person_logits.reshape(1, -1),
                        torch.tensor([person_target], dtype=torch.long, device=device),
                    )
                )
                selected_pairs.append((time_target, person_target))
    if not count_losses:
        raise RuntimeError("owned count-time pointer loss has no supervised bursts")
    count_loss = torch.stack(count_losses).mean()
    time_loss = (
        torch.stack(time_losses).mean()
        if time_losses
        else count_loss.new_zeros(())
    )
    person_loss = (
        torch.stack(person_losses).mean()
        if person_losses
        else count_loss.new_zeros(())
    )
    total = count_loss + time_loss + person_loss
    return (
        total,
        float(count_loss.detach().cpu()),
        float(time_loss.detach().cpu()),
        float(person_loss.detach().cpu()),
        supervised_bursts,
    )


@torch.inference_mode()
def _predict_exits(
    model: OwnedCountTimePointerModel,
    rows: Sequence[WorldRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    from pipeline.passage.settlement import SettledEvent

    model.eval()
    output: dict[str, list[Any]] = {}
    for row in rows:
        events = []
        for burst_index, burst in enumerate(row.bursts):
            encoded = model.encode(burst, device)
            count_choice = int(model.count_logits(encoded).argmax().item())
            selected_pairs: list[tuple[int, int]] = []
            for slot_index in range(count_choice):
                time_logits = model.time_logits(
                    burst,
                    encoded,
                    slot_index,
                    selected_pairs=selected_pairs,
                )
                time_choice = int(time_logits.argmax().item())
                if float(time_logits[time_choice]) <= -1e8:
                    break
                person_logits = model.person_logits(
                    burst,
                    encoded,
                    time_choice,
                    slot_index,
                    selected_pairs=selected_pairs,
                )
                person_choice = int(person_logits.argmax().item())
                if float(person_logits[person_choice]) <= -1e8:
                    break
                evidence_ms = float(burst.timestamps_ms[time_choice])
                events.append(
                    SettledEvent(
                        stream_id=row.world_id,
                        direction="exit",
                        emitted_at_ms=float(burst.readout_ms),
                        evidence_ids=(
                            f"owned-time-pointer:{burst_index}:slot:{slot_index}:person:{person_choice}",
                        ),
                        evidence_timestamps_ms=(evidence_ms,),
                        settlement="single",
                    )
                )
                selected_pairs.append((time_choice, person_choice))
        output[row.world_id] = events
    return output

def _baseline_events(
    rows: Sequence[WorldRow],
) -> dict[str, list[Any]]:
    output = {}
    for row in rows:
        if row.baseline_events is None:
            raise RuntimeError("baseline scoring requires retained events")
        output[row.world_id] = list(row.baseline_events)
    return output


def _candidate_events(
    predicted: Mapping[str, Sequence[Any]],
    baseline: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    output = {}
    for world_id, baseline_events in baseline.items():
        output[world_id] = sorted(
            list(baseline_events) + list(predicted.get(world_id, ())),
            key=lambda event: (
                float(event.emitted_at_ms),
                str(event.direction),
                tuple(event.evidence_ids),
            ),
        )
    return output


def _score(
    rows: Sequence[WorldRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    events = []
    truth = []
    observable = set()
    family_by_stream = {}
    for row in rows:
        if row.example is None:
            raise RuntimeError("scoring requires retained examples")
        events.extend(events_by_world.get(row.world_id, ()))
        truth.extend(row.example.truth_events)
        observable.update(row.example.observable_event_keys)
        family_by_stream[row.world_id] = row.family
    return training._score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _score_groups(
    rows: Sequence[WorldRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    result = {
        "overall": _score(rows, events_by_world),
        "by_family": {},
        "by_pattern": {},
    }
    for family in sorted({row.family for row in rows}):
        selected = [row for row in rows if row.family == family]
        result["by_family"][family] = _score(
            selected,
            events_by_world,
        )
    for pattern in sorted({row.pattern for row in rows}):
        selected = [row for row in rows if row.pattern == pattern]
        result["by_pattern"][pattern] = _score(
            selected,
            events_by_world,
        )
    return result


def _validation_selection_key(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    validation_loss: float,
) -> tuple[float, ...]:
    """Prefer zero-regression additions before multiplicity gain or CE loss."""
    c_overall = candidate["overall"]
    b_overall = baseline["overall"]
    c_triple = candidate["by_pattern"]["triple_exit_close"]
    b_triple = baseline["by_pattern"]["triple_exit_close"]
    c_multi = candidate["by_family"]["multi_crossing"]
    b_multi = baseline["by_family"]["multi_crossing"]
    c_dense = candidate["by_family"]["dense_crowd"]
    b_dense = baseline["by_family"]["dense_crowd"]
    c_local = candidate["by_family"]["local_multiplicity"]
    b_local = baseline["by_family"]["local_multiplicity"]

    def increase(left: int | float, right: int | float) -> float:
        return float(max(0.0, float(left) - float(right)))

    triple_gain = int(c_triple["confusion"]["tp"]) - int(b_triple["confusion"]["tp"])
    multi_gain = int(c_multi["confusion"]["tp"]) - int(b_multi["confusion"]["tp"])
    overall_gain = int(c_overall["confusion"]["tp"]) - int(b_overall["confusion"]["tp"])
    return (
        increase(c_overall["duplicates"], b_overall["duplicates"]),
        increase(c_overall["confusion"]["fp"], b_overall["confusion"]["fp"]),
        increase(c_overall["wrong_direction"], b_overall["wrong_direction"]),
        increase(c_triple["duplicates"], b_triple["duplicates"]),
        increase(c_multi["duplicates"], b_multi["duplicates"]),
        increase(c_dense["confusion"]["fp"], b_dense["confusion"]["fp"]),
        increase(c_local["confusion"]["fp"], b_local["confusion"]["fp"]),
        float(-triple_gain),
        float(-multi_gain),
        float(-overall_gain),
        float(validation_loss),
    )


def _fp_fn(metric: Mapping[str, Any]) -> int:
    confusion = metric["confusion"]
    return int(confusion["fp"]) + int(confusion["fn"])


def _accept(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    c_overall = candidate["overall"]
    b_overall = baseline["overall"]
    c_local = candidate["by_family"]["local_multiplicity"]
    b_local = baseline["by_family"]["local_multiplicity"]
    c_multi = candidate["by_family"]["multi_crossing"]
    b_multi = baseline["by_family"]["multi_crossing"]
    c_triple = candidate["by_pattern"]["triple_exit_close"]
    b_triple = baseline["by_pattern"]["triple_exit_close"]
    c_local_double = candidate["by_pattern"]["local_double_exit"]
    b_local_double = baseline["by_pattern"]["local_double_exit"]
    triple_gain = int(c_triple["confusion"]["tp"]) - int(
        b_triple["confusion"]["tp"]
    )
    multi_gain = int(c_multi["confusion"]["tp"]) - int(
        b_multi["confusion"]["tp"]
    )
    overall_gain = int(c_overall["confusion"]["tp"]) - int(
        b_overall["confusion"]["tp"]
    )
    checks = {
        "triple_exit_close_tp_gain": triple_gain
        >= int(ACCEPTANCE["triple_exit_close_tp_gain_min"]),
        "triple_exit_close_fp": int(c_triple["confusion"]["fp"])
        <= int(b_triple["confusion"]["fp"]),
        "triple_exit_close_duplicates": int(c_triple["duplicates"])
        <= int(b_triple["duplicates"]),
        "triple_exit_close_wrong_direction": int(
            c_triple["wrong_direction"]
        )
        <= int(b_triple["wrong_direction"]),
        "multi_crossing_tp_gain": multi_gain
        >= int(ACCEPTANCE["multi_crossing_tp_gain_min"]),
        "multi_crossing_fp": int(c_multi["confusion"]["fp"])
        <= int(b_multi["confusion"]["fp"]),
        "multi_crossing_duplicates": int(c_multi["duplicates"])
        <= int(b_multi["duplicates"]),
        "multi_crossing_wrong_direction": int(
            c_multi["wrong_direction"]
        )
        <= int(b_multi["wrong_direction"]),
        "local_multiplicity_fp": int(c_local["confusion"]["fp"])
        <= int(b_local["confusion"]["fp"]),
        "local_multiplicity_fn": int(c_local["confusion"]["fn"])
        <= int(b_local["confusion"]["fn"]),
        "local_multiplicity_duplicates": int(c_local["duplicates"])
        <= int(b_local["duplicates"]),
        "local_multiplicity_wrong_direction": int(
            c_local["wrong_direction"]
        )
        <= int(b_local["wrong_direction"]),
        "local_double_exit_fp": int(c_local_double["confusion"]["fp"])
        <= int(b_local_double["confusion"]["fp"]),
        "local_double_exit_fn": int(c_local_double["confusion"]["fn"])
        <= int(b_local_double["confusion"]["fn"]),
        "local_double_exit_duplicates": int(
            c_local_double["duplicates"]
        )
        <= int(b_local_double["duplicates"]),
        "local_double_exit_wrong_direction": int(
            c_local_double["wrong_direction"]
        )
        <= int(b_local_double["wrong_direction"]),
        "overall_fp": int(c_overall["confusion"]["fp"])
        <= int(b_overall["confusion"]["fp"]),
        "overall_duplicates": int(c_overall["duplicates"])
        <= int(b_overall["duplicates"]),
        "overall_wrong_direction": int(c_overall["wrong_direction"])
        <= int(b_overall["wrong_direction"]),
        "overall_tp_gain": overall_gain
        >= int(ACCEPTANCE["overall_tp_gain_min"]),
    }
    for family, key in (
        ("continuous_stream", "continuous"),
        ("handoff_robustness", "handoff"),
        ("tangential_edge_transfer", "tangential"),
    ):
        c_metric = candidate["by_family"][family]
        b_metric = baseline["by_family"][family]
        checks[f"{key}_fp_fn"] = _fp_fn(c_metric) <= _fp_fn(b_metric)
        checks[f"{key}_duplicates"] = int(c_metric["duplicates"]) <= int(
            b_metric["duplicates"]
        )
        checks[f"{key}_wrong_direction"] = int(
            c_metric["wrong_direction"]
        ) <= int(b_metric["wrong_direction"])
    c_dense = candidate["by_family"]["dense_crowd"]
    b_dense = baseline["by_family"]["dense_crowd"]
    checks["dense_fp"] = int(c_dense["confusion"]["fp"]) <= int(
        b_dense["confusion"]["fp"]
    )
    checks["dense_fn"] = int(c_dense["confusion"]["fn"]) <= int(
        b_dense["confusion"]["fn"]
    )
    checks["dense_duplicates"] = int(c_dense["duplicates"]) <= int(
        b_dense["duplicates"]
    )
    checks["dense_wrong_direction"] = int(
        c_dense["wrong_direction"]
    ) <= int(b_dense["wrong_direction"])
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "triple_exit_close_tp_gain": triple_gain,
        "multi_crossing_tp_gain": multi_gain,
        "overall_tp_gain": overall_gain,
    }


def _freeze_payload() -> dict[str, Any]:
    _assert_source_protocol()
    if not SMOKE.is_file():
        raise FileNotFoundError(f"technical smoke must precede freeze: {SMOKE}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    abort = json.loads(V1_ABORT.read_text(encoding="utf-8"))
    if abort.get("decision") != "launch_aborted_no_scientific_result":
        raise RuntimeError("owned count-time pointer v1 abort provenance changed")
    qualification = json.loads(QUALIFICATION.read_text(encoding="utf-8"))
    if qualification.get("seed") != 2026118970:
        raise RuntimeError("anonymous-token qualification seed changed")
    rejected = json.loads(REJECTED_TIME_SET.read_text(encoding="utf-8"))
    diagnostic = json.loads(STOP_DIAGNOSTIC.read_text(encoding="utf-8"))
    if rejected.get("protocol", {}).get("dev_seed") != 2026119052:
        raise RuntimeError("rejected time-set dev seed changed")
    if diagnostic.get("decision") != "reformulate_stop_out_of_frame_softmax":
        raise RuntimeError("STOP-collapse diagnosis changed")
    return {
        "schema_version": 1,
        "kind": "passage_burst_residual_owned_count_time_pointer_information_freeze",
        "variant": VARIANT,
        "date": "2026-11-06",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Can a count-first residual pointer recover close P065-missed exits "
            "without duplicate echoes when each burst explicitly includes the "
            "causal decoded P065 exit proposals it must complement?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "training_source": {
            "path": str(TRAINING_SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(TRAINING_SOURCE),
        },
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": {
            "path": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SMOKE),
            "safe_epoch_zero_residual_events": smoke.get("safe_epoch_zero_residual_events"),
            "proposal_bursts": smoke.get("proposal_bursts"),
        },
        "v1_launch_abort": {
            "path": str(V1_ABORT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(V1_ABORT),
            "seed_disposition": abort["seed_disposition"],
            "retry_policy": abort["retry_policy"],
        },
        "anonymous_token_evidence": {
            "path": str(QUALIFICATION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(QUALIFICATION),
            "seed": 2026118970,
            "decision": qualification.get("decision"),
            "residual_token_coverage": qualification["summary"]["overall"]["residual_token_coverage"],
            "canonical_timing_coverage": qualification["summary"]["overall"]["canonical_timing_coverage"],
            "candidate_token_p95": qualification["summary"]["overall"]["candidate_token_count"]["p95"],
            "reason_for_new_factorization": (
                "Raw person-time support was strong but a flat token candidate set "
                "failed its frozen boundedness gate. This branch does not prefilter "
                "raw tokens. It compresses the full scene before event assignment."
            ),
        },
        "rejected_time_set_evidence": {
            "result": str(REJECTED_TIME_SET.relative_to(ROOT)).replace("\\", "/"),
            "result_sha256": sha256_file(REJECTED_TIME_SET),
            "stop_diagnostic": str(STOP_DIAGNOSTIC.relative_to(ROOT)).replace("\\", "/"),
            "stop_diagnostic_sha256": sha256_file(STOP_DIAGNOSTIC),
            "dev_seed": 2026119052,
            "train_positive_coverage": rejected["train_population"]["positive_coverage"],
            "dev_positive_coverage": rejected["dev_population"]["positive_coverage"],
            "max_train_time_steps": rejected["train_population"]["max_time_steps"],
            "fit_stop_fraction": diagnostic["fit_target_balance"]["stop_fraction"],
            "validation_stop_fraction": diagnostic["validation_target_balance"]["stop_fraction"],
            "reason_for_count_first": (
                "The compressed time representation retained complete positive target "
                "coverage, but about 87% of ordered time targets were STOP. Count-first "
                "factorization removes STOP from frame selection while preserving zero-"
                "residual bursts as count=0 supervision."
            ),
        },
        "rejected_count_pointer_evidence": {
            "path": str(REJECTED_COUNT_POINTER.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(REJECTED_COUNT_POINTER),
            "decision": json.loads(REJECTED_COUNT_POINTER.read_text(encoding="utf-8")).get("decision"),
            "observed_failure": (
                "The prior count-time pointer added 23 residual events on independent dev: "
                "15 true recoveries and 8 false events, with duplicate count also increasing "
                "by exactly 8. Its tick input contained P065 hidden state and exit logits but "
                "no explicit decoded-P065 proposal ownership map."
            ),
        },
        "proposal_ownership_contract": {
            "channels": [
                "clipped decoded-P065 exit-proposal count divided by 4",
                "binary impulse at the nearest feature tick to each proposal evidence timestamp",
                "clipped normalized distance to the nearest proposal evidence timestamp",
            ],
            "causality": (
                "Only decoded P065 exit proposals with decision_timestamp_ms <= burst readout "
                "are included. Future support settlement is never read; this avoids leaking "
                "the up-to-3000 ms P065 support-settlement outcome into the 1500 ms readout."
            ),
            "runtime_visibility": "Derived from the same P065 decoder peaks that already define the burst.",
            "truth_or_identity_input": False,
        },
        "route_family_closed": {
            "route_pointer_result": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-pointer-information-v1-result-20261104.json"
            ),
            "route_set_diagnostic": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-pointer-train-route-set-diagnostic-20261104.json"
            ),
            "reason": (
                "Persistent route coverage was not stable in multi-crossing, even "
                "with complete scorer labels or set-valued fragmented owners."
            ),
        },
        "target": (
            "For each observable P065 residual exit, choose the nearest clean "
            "runtime-visible inside person token within canonical association. "
            "Its feature tick is the time target and its anonymous person slot is "
            "the within-tick target. Residuals must use distinct person-time "
            f"pairs. Every supervised burst has one count target 0..{int(PROTOCOL['max_residual_events_per_burst'])}. Zero-"
            "residual bursts have no time or person target. "
            "Positive bursts without complete clean token support are excluded, "
            "not converted to negatives."
        ),
        "selection": (
            "Epoch zero is an exact-P065 residual fallback because the count head is "
            "initialized to count=0. Over ten fixed epochs on the deterministic "
            + (
                "pattern-hash 80/20 split followed by frozen bidirectional population-gate-preserving rebalancing, "
                if VARIANT in {"v3", "v4", "v5", "v6"}
                else "pattern-stratified 80/20 train split, "
            )
            + "select lexicographically by settled "
            "validation safety first: overall duplicate increase, overall FP increase, "
            "wrong-direction increase, triple/multi duplicate increase, dense/local FP "
            "increase; then maximize triple-close, multi-crossing and overall TP gains; "
            "validation CE is the final tie-breaker. Count, time and person CE retain "
            "fixed weight 1. No probability threshold, family weight or post-filter is selected."
        ),
        "runtime_output": (
            f"Residual count is argmax over 0..{int(PROTOCOL['max_residual_events_per_burst'])}. For that many ordered slots, "
            "argmax chooses only bounded real feature ticks, then one shared argmax "
            "head chooses an active inside person slot. Each tick state is conditioned "
            "on causal decoded-P065 proposal ownership. The exact selected feature "
            "timestamp becomes residual event evidence time; every original P065 event is retained exactly."
        ),
        "identity_policy": (
            "No tracker ID, route ID, actor identity, recognition identity, or "
            "cross-camera identity enters learned tensors. Synthetic actor identity "
            "labels only the chosen person-time target after runtime features exist."
        ),
        "if_passes": (
            "Authorizes a separately frozen fresh synthetic holdout for the ownership-conditioned count-"
            "time pointer candidate. V5 holdout must include a fresh targeted count-3 component plus broad "
            "unmined safety coverage. Reviewed-real veto is allowed only if that holdout passes."
            if VARIANT == "v5"
            else "Authorizes a separately frozen fresh synthetic holdout for the ownership-conditioned count-"
            "time pointer candidate, then the reviewed-real veto only if holdout passes."
        ),
        "if_fails": ACCEPTANCE["failure"],
        "retry_provenance": RETRY_PROVENANCE,
        "targeted_count3_training": (
            {
                "enabled": True,
                "policy": PROTOCOL["targeted_count3_train"],
                "selection_input": (
                    "synthetic training truth plus frozen P065 residual matching only; "
                    "no candidate-model score, validation result, dev result, reviewed-real "
                    "value, threshold, or post-filter participates in acquisition"
                ),
                "fit_policy": "selected rows are appended to fit only after ordinary fit/validation split",
                "validation_policy": "ordinary unmined validation only",
                "dev_policy": "ordinary unmined dev only",
            }
            if VARIANT == "v5"
            else {"enabled": False}
        ),
        "overflow_supervision_contract": (
            {
                "enabled": True,
                "policy": PROTOCOL["overflow_policy"],
                "max_residual_events_per_burst": int(
                    PROTOCOL["max_residual_events_per_burst"]
                ),
                "overflow_is_supervised": False,
                "overflow_is_converted_to_negative": False,
                "accounting": (
                    "Every observable >2-residual burst increments both overflow and "
                    "incomplete_positive, so it lowers the same train/dev positive-coverage "
                    "metric that is frozen at >=0.90. It remains present in settled runtime "
                    "scoring and can therefore still contribute false negatives."
                ),
                "train_positive_coverage_min": float(
                    POPULATION_GATE["train_positive_coverage_min"]
                ),
                "dev_positive_coverage_min": float(
                    POPULATION_GATE["dev_positive_coverage_min"]
                ),
            }
            if VARIANT == "v6"
            else {"enabled": False}
        ),
        "helper_sha256": sha256_file(Path(__file__)),
        "token_source_sha256": sha256_file(Path(source.__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "owner_sources": source_bindings(scored_runtime_only=True),
    }


def _technical_items() -> tuple[Any, ...]:
    counts = {
        "multi_crossing": 24 if VARIANT in {"v4", "v5"} else 12,
        "continuous_stream": 4,
        "local_multiplicity": 24 if VARIANT in {"v4", "v5"} else 12,
        "handoff_robustness": 8,
        "dense_crowd": 8,
        "tangential_edge_transfer": 4,
    }
    items, _ = source._selected_items(seed=TECHNICAL_SEED, counts=counts)
    wanted_patterns = {
        ("multi_crossing", "triple_exit_close"),
        ("multi_crossing", "triple_exit_staggered"),
        ("local_multiplicity", "local_double_exit"),
        ("local_multiplicity", "local_exit_single_confuser"),
    }
    wanted_context = {
        "continuous_stream",
        "dense_crowd",
        "handoff_robustness",
        "tangential_edge_transfer",
    }
    selected = []
    seen_patterns = set()
    seen_context = set()
    pattern_quota = {
        key: (4 if VARIANT in {"v4", "v5"} else 1)
        for key in wanted_patterns
    }
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        key = (family, pattern)
        if key in wanted_patterns and pattern_quota[key] > 0:
            selected.append(item)
            pattern_quota[key] -= 1
            seen_patterns.add(key)
        elif family in wanted_context and family not in seen_context:
            selected.append(item)
            seen_context.add(family)
    if (
        seen_patterns != wanted_patterns
        or seen_context != wanted_context
        or any(pattern_quota.values())
    ):
        raise RuntimeError("technical smoke did not cover retained contexts")
    return tuple(selected)


def _technical_smoke() -> dict[str, Any]:
    _assert_source_protocol()
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    rows = []
    for index, item in enumerate(_technical_items()):
        world = source._token_world_for_item(
            item,
            prove_feature_parity=(index == 0),
        )
        rows.append(_prepare_world(base, world, retain_example=False))
    positive = next(
        (
            burst
            for row in rows
            for burst in row.bursts
            if burst.supervised and burst.residual_count > 0
        ),
        None,
    )
    zero = next(
        (
            burst
            for row in rows
            for burst in row.bursts
            if burst.supervised and burst.residual_count == 0
        ),
        None,
    )
    if positive is None or zero is None:
        raise RuntimeError("technical smoke lacks positive or zero-residual burst")
    loss_rows = list(rows)
    count3_exercised = False
    if VARIANT in {"v4", "v5"}:
        technical_count3 = None
        technical_row = None
        for row in rows:
            for burst in row.bursts:
                pairs = [
                    (int(time_index), int(person_index))
                    for time_index, person_index in burst.person_mask.nonzero(
                        as_tuple=False
                    ).tolist()
                ]
                if len(pairs) < 3:
                    continue
                chosen = pairs[:3]
                technical_count3 = replace(
                    burst,
                    time_targets=torch.tensor(
                        [time_index for time_index, _person_index in chosen],
                        dtype=torch.long,
                    ),
                    person_targets=torch.tensor(
                        [person_index for _time_index, person_index in chosen],
                        dtype=torch.long,
                    ),
                    supervised=True,
                    residual_count=3,
                )
                technical_row = replace(
                    row,
                    world_id=f"{row.world_id}:technical-count3",
                    bursts=(technical_count3,),
                    overflow_bursts=0,
                    incomplete_positive_bursts=0,
                )
                break
            if technical_count3 is not None:
                break
        if technical_row is None:
            raise RuntimeError(
                "V4 technical smoke lacks three runtime-visible person-time pairs"
            )
        loss_rows.append(technical_row)
        count3_exercised = True
    max_time_steps = max(len(burst.timestamps_ms) for row in rows for burst in row.bursts)
    if max_time_steps > int(PROTOCOL["max_time_steps_per_burst"]):
        raise RuntimeError("technical burst exceeds frozen time-step bound")
    proposal_bursts = 0
    max_proposal_count = 0
    for row in rows:
        for burst in row.bursts:
            if burst.time_features.shape[-1] != TIME_INPUT_DIM:
                raise RuntimeError("technical ownership feature dimension drifted")
            channels = burst.time_features[:, -PROPOSAL_FEATURE_DIM:]
            expected_count = min(1.0, float(burst.p065_peak_count) / PROPOSAL_COUNT_SCALE)
            if not torch.allclose(
                channels[:, 0], torch.full_like(channels[:, 0], expected_count), atol=0.0, rtol=0.0
            ):
                raise RuntimeError("P065 proposal count channel is inconsistent")
            if bool(((channels[:, 1] < 0.0) | (channels[:, 1] > 1.0)).any()):
                raise RuntimeError("P065 proposal impulse escaped [0,1]")
            if bool(((channels[:, 2] < 0.0) | (channels[:, 2] > 1.0)).any()):
                raise RuntimeError("P065 proposal distance escaped [0,1]")
            if burst.p065_peak_count:
                proposal_bursts += 1
                max_proposal_count = max(max_proposal_count, int(burst.p065_peak_count))
                if float(channels[:, 1].sum()) < 1.0:
                    raise RuntimeError("P065 proposal impulse missing for nonempty burst")
            elif float(channels[:, 1].abs().max()) != 0.0 or not bool((channels[:, 2] == 1.0).all()):
                raise RuntimeError("empty P065 proposal channels are not neutral")
    if proposal_bursts < 1:
        raise RuntimeError("technical smoke lacks a P065 proposal-conditioned burst")

    torch.manual_seed(TECHNICAL_SEED)
    model = OwnedCountTimePointerModel()
    count_classes = int(model.count_head[-1].out_features)
    pointer_slots = int(model.slot.num_embeddings)
    expected_slots = int(PROTOCOL["max_residual_events_per_burst"])
    if count_classes != expected_slots + 1 or pointer_slots != expected_slots:
        raise RuntimeError(
            "owned pointer capacity does not match frozen residual-count protocol"
        )
    if VARIANT in {"v4", "v5"} and not count3_exercised:
        raise RuntimeError("three-slot technical smoke did not exercise count-3 capacity")
    initial_predictions = _predict_exits(model, rows, device=torch.device("cpu"))
    initial_residual_events = sum(len(events) for events in initial_predictions.values())
    if initial_residual_events != 0:
        raise RuntimeError("safe epoch-zero initialization emitted residual events")
    loss, count_loss, time_loss, person_loss, supervised = _loss(
        model,
        loss_rows,
        device=torch.device("cpu"),
    )
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("owned count-time pointer technical loss is not finite")
    loss.backward()
    finite_gradient = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    if not finite_gradient:
        raise RuntimeError("owned count-time pointer technical gradient is not finite")

    multi = next(
        burst
        for row in rows
        for burst in row.bursts
        if bool((burst.person_mask.sum(dim=1) >= 2).any())
    )
    tick = int((multi.person_mask.sum(dim=1) >= 2).nonzero(as_tuple=False)[0].item())
    permutation = torch.arange(live.MAX_PEOPLE - 1, -1, -1, dtype=torch.long)
    permuted = replace(
        multi,
        person_features=multi.person_features[:, permutation],
        person_mask=multi.person_mask[:, permutation],
    )
    model.eval()
    with torch.inference_mode():
        left_encoded = model.encode(multi, torch.device("cpu"))
        right_encoded = model.encode(permuted, torch.device("cpu"))
        left_count = model.count_logits(left_encoded)
        right_count = model.count_logits(right_encoded)
        left_time = model.time_logits(multi, left_encoded, 0)
        right_time = model.time_logits(permuted, right_encoded, 0)
        left_people = model.person_logits(multi, left_encoded, tick, 0)
        right_people = model.person_logits(permuted, right_encoded, tick, 0)
    count_permutation_error = float((left_count - right_count).abs().max())
    time_permutation_error = float((left_time - right_time).abs().max())
    person_permutation_error = float(
        (left_people[permutation] - right_people).abs().max()
    )
    if max(count_permutation_error, time_permutation_error, person_permutation_error) > 1e-6:
        raise AssertionError("anonymous person-slot permutation changed pointer scores")

    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_owned_count_time_pointer_routing_smoke",
        "date": "2026-11-06",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(rows),
        "feature_parity": True,
        "finite_loss": True,
        "finite_gradient": True,
        "count_loss": count_loss,
        "time_loss": time_loss,
        "person_loss": person_loss,
        "supervised_bursts": supervised,
        "max_time_steps": max_time_steps,
        "time_input_dim": TIME_INPUT_DIM,
        "proposal_feature_dim": PROPOSAL_FEATURE_DIM,
        "proposal_bursts": proposal_bursts,
        "max_p065_proposals_per_burst": max_proposal_count,
        "safe_epoch_zero_residual_events": initial_residual_events,
        "count3_exercised": count3_exercised,
        "count3_exercise_policy": (
            "Three-slot technical-only slot/gradient exercise built from three distinct "
            "runtime-visible person-time pairs; not train/dev or model-selection evidence."
            if count3_exercised
            else None
        ),
        "count_classes": count_classes,
        "pointer_slots": pointer_slots,
        "count_slot_permutation_max_error": count_permutation_error,
        "time_slot_permutation_max_error": time_permutation_error,
        "person_slot_permutation_max_error": person_permutation_error,
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "token_source_sha256": sha256_file(Path(source.__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "policy": (
            "Technical-only smoke. No train/dev population, epoch selection, "
            "candidate scoring, holdout, runtime change, or reviewed-real evidence."
        ),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result

def _write_failure(
    *,
    stage: str,
    error: Exception,
    train_population: Mapping[str, Any] | None = None,
    fit_population: Mapping[str, Any] | None = None,
    base_fit_population: Mapping[str, Any] | None = None,
    validation_population: Mapping[str, Any] | None = None,
    dev_population: Mapping[str, Any] | None = None,
    targeted_count3_training: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_owned_count_time_pointer_information_result",
        "date": "2026-11-06",
        "decision": "reject_before_runtime_integration",
        "failure_stage": stage,
        "failure": {
            "type": type(error).__name__,
            "message": str(error),
        },
        "synthetic_only": True,
        "reviewed_real_used": False,
        "holdout_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "helper_sha256": sha256_file(Path(__file__)),
        "token_source_sha256": sha256_file(Path(source.__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": (
                "consumed_if_generation_started_do_not_reuse"
            ),
            f"dev_seed_{PROTOCOL['dev_seed']}": (
                "consumed_if_generation_started_otherwise_retired_do_not_reuse"
            ),
            f"model_seed_{PROTOCOL['model_seed']}": (
                "consumed_if_training_started_otherwise_retired_do_not_reuse"
            ),
            **(
                {
                    f"targeted_count3_seed_{PROTOCOL['targeted_count3_train']['seed']}": (
                        "consumed_if_targeted_fit_acquisition_started_otherwise_retired_do_not_reuse"
                    )
                }
                if VARIANT == "v5"
                else {}
            ),
        },
    }
    for key, value in (
        ("train_population", train_population),
        ("fit_population", fit_population),
        ("base_fit_population", base_fit_population),
        ("validation_population", validation_population),
        ("dev_population", dev_population),
        ("targeted_count3_training", targeted_count3_training),
    ):
        if value is not None:
            result[key] = value
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _run() -> dict[str, Any]:
    _assert_source_protocol()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol",
        "population_gate",
        "acceptance",
        "helper_sha256",
        "token_source_sha256",
        "training_source_sha256",
        "technical_smoke",
        "anonymous_token_evidence",
        "rejected_time_set_evidence",
        "rejected_count_pointer_evidence",
        "proposal_ownership_contract",
        "retry_provenance",
        "targeted_count3_training",
        "overflow_supervision_contract",
        "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"owned count-time pointer freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        smoke.get("seed") != TECHNICAL_SEED
        or smoke.get("helper_sha256") != expected["helper_sha256"]
        or smoke.get("token_source_sha256") != expected["token_source_sha256"]
        or smoke.get("training_source_sha256")
        != expected["training_source_sha256"]
    ):
        raise RuntimeError("owned count-time pointer smoke does not match helper")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after owned count-time pointer freeze")

    train_population = None
    fit_population = None
    base_fit_population = None
    validation_population = None
    dev_population = None
    targeted_count3_training = None
    stage = "train_generation"
    with exclusive_heavy_job(ROOT, action="burst-residual-owned-count-time-pointer"):
        try:
            train_rows, train_patterns = _build(
                "train",
                base=base,
                retain_example=True,
            )
            train_population = _population(train_rows)
            train_population["pattern_population"] = train_patterns
            stage = "frozen_train_population_gate"
            _require_train_population(train_population)
            fit_rows, validation_rows = _split_fit_validation(train_rows)
            base_fit_population = _population(fit_rows)
            validation_population = _population(validation_rows)
            if VARIANT == "v5":
                stage = "targeted_count3_fit_acquisition"
                targeted_rows, targeted_count3_training = _build_targeted_count3_fit(
                    base=base,
                )
                fit_rows.extend(targeted_rows)
            fit_population = _population(fit_rows)
            stage = "fit_validation_population_gate"
            _require_fit_validation(
                fit_population,
                validation_population,
            )

            validation_baseline_events = _baseline_events(validation_rows)
            validation_baseline = _score_groups(validation_rows, validation_baseline_events)

            stage = "model_training"
            torch.manual_seed(int(PROTOCOL["model_seed"]))
            random.seed(int(PROTOCOL["model_seed"]))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
            torch.use_deterministic_algorithms(True)
            torch.set_num_threads(1)
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            model = OwnedCountTimePointerModel().to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(PROTOCOL["learning_rate"]),
                weight_decay=float(PROTOCOL["weight_decay"]),
            )
            rng = random.Random(int(PROTOCOL["model_seed"]))
            history = []
            model.eval()
            with torch.inference_mode():
                initial_loss, initial_count, initial_time, initial_person, initial_bursts = _loss(
                    model, validation_rows, device=device
                )
                initial_predicted = _predict_exits(model, validation_rows, device=device)
                initial_candidate_events = _candidate_events(initial_predicted, validation_baseline_events)
                initial_candidate = _score_groups(validation_rows, initial_candidate_events)
            initial_key = _validation_selection_key(
                initial_candidate, validation_baseline, validation_loss=float(initial_loss.cpu())
            )
            if any(initial_predicted.values()):
                raise RuntimeError("safe epoch-zero count initialization emitted residual events")
            best_loss = float(initial_loss.cpu())
            best_epoch = 0
            best_selection_key = initial_key
            best_state = deepcopy(model.state_dict())
            print(json.dumps({
                "phase": "owned_count_time_pointer_train_initial",
                "epoch": 0,
                "validation_loss": best_loss,
                "validation_count_loss": initial_count,
                "validation_time_loss": initial_time,
                "validation_person_loss": initial_person,
                "validation_supervised_bursts": initial_bursts,
                "selection_key": list(initial_key),
            }), flush=True)
            for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
                model.train()
                ordered = list(fit_rows)
                rng.shuffle(ordered)
                train_total = 0.0
                train_batches = 0
                batch_size = int(PROTOCOL["batch_worlds"])
                for start in range(0, len(ordered), batch_size):
                    batch = ordered[start : start + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    loss, _count_loss, _time, _person, _bursts = _loss(
                        model,
                        batch,
                        device=device,
                    )
                    loss.backward()
                    optimizer.step()
                    train_total += float(loss.detach().cpu())
                    train_batches += 1
                model.eval()
                with torch.inference_mode():
                    val_loss, val_count, val_time, val_person, val_bursts = _loss(
                        model,
                        validation_rows,
                        device=device,
                    )
                with torch.inference_mode():
                    validation_predicted = _predict_exits(model, validation_rows, device=device)
                    validation_candidate_events = _candidate_events(
                        validation_predicted, validation_baseline_events
                    )
                    validation_candidate = _score_groups(
                        validation_rows, validation_candidate_events
                    )
                selection_key = _validation_selection_key(
                    validation_candidate, validation_baseline,
                    validation_loss=float(val_loss.cpu()),
                )
                row = {
                    "epoch": epoch,
                    "train_loss": train_total / max(1, train_batches),
                    "validation_loss": float(val_loss.cpu()),
                    "validation_count_loss": val_count,
                    "validation_time_loss": val_time,
                    "validation_person_loss": val_person,
                    "validation_supervised_bursts": val_bursts,
                    "selection_key": list(selection_key),
                    "validation_overall": {
                        "tp": int(validation_candidate["overall"]["confusion"]["tp"]),
                        "fp": int(validation_candidate["overall"]["confusion"]["fp"]),
                        "fn": int(validation_candidate["overall"]["confusion"]["fn"]),
                        "duplicates": int(validation_candidate["overall"]["duplicates"]),
                    },
                }
                history.append(row)
                print(
                    json.dumps(
                        {"phase": "owned_count_time_pointer_train", **row}
                    ),
                    flush=True,
                )
                if tuple(selection_key) < tuple(best_selection_key):
                    best_loss = float(val_loss)
                    best_epoch = epoch
                    best_selection_key = tuple(selection_key)
                    best_state = deepcopy(model.state_dict())
            if best_state is None or best_epoch is None:
                raise RuntimeError("owned count-time pointer epoch selection failed")
            model.load_state_dict(best_state)
            model.eval()
            with torch.inference_mode():
                selected_validation_predicted = _predict_exits(model, validation_rows, device=device)
                selected_validation_events = _candidate_events(
                    selected_validation_predicted, validation_baseline_events
                )
                selected_validation_candidate = _score_groups(
                    validation_rows, selected_validation_events
                )

            stage = "independent_dev_generation"
            dev_rows, dev_patterns = _build(
                "dev",
                base=base,
                retain_example=True,
            )
            dev_population = _population(dev_rows)
            dev_population["pattern_population"] = dev_patterns
            stage = "frozen_train_dev_population_gate"
            _require_population(train_population, dev_population)
            if source_bindings(scored_runtime_only=True) != freeze[
                "owner_sources"
            ]:
                raise RuntimeError(
                    "Passage scored sources changed during owned count-time pointer run"
                )
            stage = "independent_dev_scoring"
            predicted = _predict_exits(
                model,
                dev_rows,
                device=device,
            )
            baseline_events = _baseline_events(dev_rows)
            candidate_events = _candidate_events(
                predicted,
                baseline_events,
            )
            candidate = _score_groups(dev_rows, candidate_events)
            baseline = _score_groups(dev_rows, baseline_events)
            acceptance = _accept(candidate, baseline)
        except Exception as error:
            return _write_failure(
                stage=stage,
                error=error,
                train_population=train_population,
                fit_population=fit_population,
                base_fit_population=base_fit_population,
                validation_population=validation_population,
                dev_population=dev_population,
                targeted_count3_training=targeted_count3_training,
            )

    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_owned_count_time_pointer_information_result",
        "date": "2026-11-06",
        "decision": (
            "eligible_for_fresh_owned_count_time_pointer_holdout"
            if acceptance["pass"]
            else "reject_before_runtime_integration"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "holdout_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": acceptance,
        "selected_epoch": best_epoch,
        "selected_validation_loss": best_loss,
        "selected_validation_runtime_key": list(best_selection_key),
        "selected_validation_baseline": validation_baseline,
        "selected_validation_candidate": selected_validation_candidate,
        "train_history": history,
        "train_population": train_population,
        "fit_population": fit_population,
        "base_fit_population": base_fit_population,
        "validation_population": validation_population,
        "dev_population": dev_population,
        "targeted_count3_training": targeted_count3_training,
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "helper_sha256": sha256_file(Path(__file__)),
        "token_source_sha256": sha256_file(Path(source.__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse",
            **(
                {
                    f"targeted_count3_seed_{PROTOCOL['targeted_count3_train']['seed']}": "consumed_do_not_reuse"
                }
                if VARIANT == "v5"
                else {}
            ),
        },
        "policy": (
            "Every P065 event remains exact. Learned additions choose residual count "
            f"0..{int(PROTOCOL['max_residual_events_per_burst'])}, real feature ticks and anonymous inside person slots while each "
            "burst explicitly receives only causal decoded-P065 proposal count/time-distance "
            "channels. Epoch zero emits no residuals. No threshold search, tracker identity, "
            "future settlement, or reviewed-real tuning is used."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise FileExistsError("owned count-time pointer freeze/result already exists")
    if not SMOKE.is_file():
        raise FileNotFoundError(f"technical smoke must precede freeze: {SMOKE}")
    payload = _freeze_payload()
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FREEZE.with_suffix(FREEZE.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(FREEZE)
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("v1", "v2", "v3", "v4", "v5", "v6"), default="v1")
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args(argv)
    _configure_variant(args.variant)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(_freeze(), indent=2, sort_keys=True))
        return
    result = _run()
    print(
        json.dumps(
            {
                "decision": result.get("decision"),
                "selected_epoch": result.get("selected_epoch"),
                "acceptance": result.get("acceptance"),
                "failure_stage": result.get("failure_stage"),
                "failure": result.get("failure"),
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()






