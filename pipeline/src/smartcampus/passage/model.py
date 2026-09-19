from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .features import SCENE_FEATURE_SCHEMA_VERSION, SceneFeatureConfig, SceneFeatureSample


ARCHITECTURE = "stateful_scene_toggle_gru_v1"

# The suffixes are historical serialization names. Runtime semantics are
# physical fixed-camera transfer, with product entry/exit mapped downstream.
STATE_NAMES = ("initial", "odd_entry", "odd_exit", "even_entry", "even_exit")
STATE_TO_INDEX = {name: index for index, name in enumerate(STATE_NAMES)}
DIRECTION_TO_TRANSFER = {"entry": "B_to_A", "exit": "A_to_B"}
TRANSFER_TO_DIRECTION = {value: key for key, value in DIRECTION_TO_TRANSFER.items()}


@dataclass(frozen=True, slots=True)
class PassageModelConfig:
    sample_hz: float
    history_ms: float
    decision_delay_ms: float
    scene_features: SceneFeatureConfig

    @property
    def feature_count(self) -> int:
        return self.scene_features.feature_count

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> "PassageModelConfig":
        values = metadata.get("feature_config")
        if not isinstance(values, Mapping):
            raise RuntimeError("passage model metadata has no feature_config")
        return cls(
            sample_hz=float(values["sample_hz"]),
            history_ms=float(values["history_ms"]),
            decision_delay_ms=float(values["decision_delay_ms"]),
            scene_features=SceneFeatureConfig(
                grid_rows=int(values["grid_rows"]),
                grid_cols=int(values["grid_cols"]),
                count_scale=float(values["count_scale"]),
                velocity_scale_per_second=float(values["velocity_scale_per_second"]),
                scale_change_scale_per_second=float(values["scale_change_scale_per_second"]),
                track_age_scale_ms=float(values["track_age_scale_ms"]),
                missing_age_scale_ms=float(values["missing_age_scale_ms"]),
                source_age_scale_ms=float(values["source_age_scale_ms"]),
                include_track_memory=bool(values.get("include_track_memory", True)),
            ),
        )


class PassageNetGRU(nn.Module):
    """Small causal Passage network used by the current training/runtime path."""

    def __init__(self, *, input_size: int, hidden_size: int = 48) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, len(STATE_NAMES))

    def forward(
        self,
        features: torch.Tensor,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = self.input_norm(features)
        if lengths is None:
            recurrent, _hidden = self.gru(values)
        else:
            packed = pack_padded_sequence(
                values,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            recurrent_packed, _hidden = self.gru(packed)
            recurrent, _ = pad_packed_sequence(
                recurrent_packed,
                batch_first=True,
                total_length=features.shape[1],
            )
        return self.head(recurrent)

    def forward_step(
        self,
        features: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one causal tick without rebuilding the preceding history."""

        values = self.input_norm(features)
        recurrent, next_hidden = self.gru(values, hidden)
        return self.head(recurrent), next_hidden


def state_payload(index: int) -> tuple[int | None, str | None]:
    name = STATE_NAMES[int(index)]
    if name == "initial":
        return None, None
    parity_name, legacy_suffix = name.split("_", maxsplit=1)
    return (1 if parity_name == "odd" else 0), DIRECTION_TO_TRANSFER[legacy_suffix]


def filter_state_probabilities(
    emission: np.ndarray,
    posterior: np.ndarray,
    transition_matrix: np.ndarray,
) -> np.ndarray:
    next_posterior = (posterior @ transition_matrix) * emission
    normalizer = float(next_posterior.sum())
    if normalizer <= 0.0 or not np.isfinite(normalizer):
        raise RuntimeError("passage state filter produced an invalid posterior")
    return next_posterior / normalizer


def decode_passage_events(
    logits: torch.Tensor,
    timestamps_ms: Sequence[float] | np.ndarray,
    *,
    decision_delay_ms: float,
    transition_matrix: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Decode parity changes using the existing causal state filter."""

    if transition_matrix is None:
        states = torch.argmax(logits, dim=-1).cpu().tolist()
    else:
        emissions = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        matrix = np.asarray(transition_matrix, dtype=np.float64)
        expected_shape = (len(STATE_NAMES), len(STATE_NAMES))
        if matrix.shape != expected_shape:
            raise ValueError(f"transition matrix must have shape {expected_shape}, got {matrix.shape}")
        posterior = np.zeros(len(STATE_NAMES), dtype=np.float64)
        posterior[STATE_TO_INDEX["initial"]] = 1.0
        filtered_states: list[int] = []
        for emission in emissions:
            posterior = filter_state_probabilities(emission, posterior, matrix)
            filtered_states.append(int(np.argmax(posterior)))
        states = filtered_states

    timestamps = tuple(float(value) for value in timestamps_ms)
    if len(states) != len(timestamps):
        raise ValueError("passage logits and timestamps must have the same length")
    events: list[dict[str, Any]] = []
    previous_parity: int | None = 0
    for step, state_index in enumerate(states):
        parity, transfer = state_payload(int(state_index))
        if parity is None:
            continue
        if parity != previous_parity:
            if transfer is None:
                raise RuntimeError("non-initial passage state has no physical transfer")
            events.append(
                {
                    "transfer": transfer,
                    "direction": TRANSFER_TO_DIRECTION[transfer],
                    "timestamp_ms": timestamps[step] - float(decision_delay_ms),
                }
            )
        previous_parity = parity
    return events


@dataclass(frozen=True, slots=True)
class LoadedPassageModel:
    model: PassageNetGRU
    config: PassageModelConfig
    transition_matrix: np.ndarray
    metadata: Mapping[str, Any]


def _feature_names_sha256(config: SceneFeatureConfig) -> str:
    return hashlib.sha256("\n".join(config.feature_names).encode("utf-8")).hexdigest()


def load_passage_model(
    model_path: Path,
    *,
    metadata_path: Path | None = None,
    device: str | torch.device = "cpu",
) -> LoadedPassageModel:
    metadata_file = metadata_path or Path(f"{model_path}.json")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    if metadata.get("architecture") != ARCHITECTURE:
        raise RuntimeError(f"unexpected passage model architecture: {metadata.get('architecture')!r}")

    config = PassageModelConfig.from_metadata(metadata)
    schema = metadata.get("feature_schema")
    if not isinstance(schema, Mapping):
        raise RuntimeError("passage model metadata has no feature_schema")
    expected_names_sha256 = _feature_names_sha256(config.scene_features)
    if (
        int(schema.get("version", -1)) != SCENE_FEATURE_SCHEMA_VERSION
        or int(schema.get("feature_count", -1)) != config.feature_count
        or str(schema.get("feature_names_sha256", "")) != expected_names_sha256
        or int(metadata.get("input_size", -1)) != config.feature_count
    ):
        raise RuntimeError("passage model feature schema does not match the production feature contract")

    hidden_size = int(metadata["hidden_size"])
    model = PassageNetGRU(input_size=config.feature_count, hidden_size=hidden_size)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    transition_payload = metadata.get("state_transition_model")
    if not isinstance(transition_payload, Mapping):
        raise RuntimeError("passage model metadata has no state transition model")
    transition_matrix = np.asarray(transition_payload["matrix"], dtype=np.float64)
    expected_shape = (len(STATE_NAMES), len(STATE_NAMES))
    if transition_matrix.shape != expected_shape:
        raise RuntimeError("passage model transition matrix has an unexpected shape")

    return LoadedPassageModel(
        model=model,
        config=config,
        transition_matrix=transition_matrix,
        metadata=metadata,
    )


@dataclass(frozen=True, slots=True)
class PassageEvent:
    transfer: str
    direction: str
    timestamp_ms: float


class PassageModelRuntime:
    """Incremental causal runtime for one fixed A+B doorway pair."""

    def __init__(self, loaded: LoadedPassageModel) -> None:
        self.loaded = loaded
        self._hidden: torch.Tensor | None = None
        self._posterior = np.zeros(len(STATE_NAMES), dtype=np.float64)
        self._posterior[STATE_TO_INDEX["initial"]] = 1.0
        self._previous_parity: int | None = 0
        self._last_timestamp_ms: float | None = None

    def reset(self) -> None:
        self._hidden = None
        self._posterior.fill(0.0)
        self._posterior[STATE_TO_INDEX["initial"]] = 1.0
        self._previous_parity = 0
        self._last_timestamp_ms = None

    @torch.inference_mode()
    def observe(self, sample: SceneFeatureSample) -> PassageEvent | None:
        timestamp_ms = float(sample.timestamp_ms)
        if self._last_timestamp_ms is not None and timestamp_ms < self._last_timestamp_ms - 1e-6:
            raise ValueError("passage model sample timestamps must be monotonic")
        self._last_timestamp_ms = timestamp_ms
        if len(sample.values) != self.loaded.config.feature_count:
            raise ValueError("passage model received an unexpected feature count")

        parameter = next(self.loaded.model.parameters())
        features = torch.tensor(
            sample.values,
            dtype=parameter.dtype,
            device=parameter.device,
        ).reshape(1, 1, -1)
        logits, self._hidden = self.loaded.model.forward_step(features, self._hidden)
        emission = torch.softmax(logits[0, 0], dim=-1).cpu().numpy().astype(np.float64)
        self._posterior = filter_state_probabilities(
            emission,
            self._posterior,
            self.loaded.transition_matrix,
        )
        state_index = int(np.argmax(self._posterior))
        parity, transfer = state_payload(state_index)
        if parity is None:
            return None

        event: PassageEvent | None = None
        if parity != self._previous_parity:
            if transfer is None:
                raise RuntimeError("non-initial passage state has no physical transfer")
            event = PassageEvent(
                transfer=transfer,
                direction=TRANSFER_TO_DIRECTION[transfer],
                timestamp_ms=timestamp_ms - self.loaded.config.decision_delay_ms,
            )
        self._previous_parity = parity
        return event
