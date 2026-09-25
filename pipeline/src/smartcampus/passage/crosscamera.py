"""Runtime-safe anonymous cross-camera geometry for Passage.

This module contains only causal bbox/timing evidence and a tiny linear scorer.
It intentionally has no actor truth, identity, ReID, training labels, or fitting
surface.  Training diagnostics may verify parity against these primitives, while
the live runtime can use them without importing the training package.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .track_sequence import TrackSequenceObservation


TRACKLET_FIELDS = (
    "source_last_seen_minus_target_birth_s",
    "decision_minus_source_last_seen_s",
    "source_track_duration_s",
    "source_last_center_x",
    "source_last_center_y",
    "source_last_width",
    "source_last_height",
    "source_last_bottom",
    "source_velocity_x",
    "source_velocity_y",
    "source_height_velocity",
    "target_first_center_x",
    "target_first_center_y",
    "target_first_width",
    "target_first_height",
    "target_first_bottom",
    "target_velocity_x",
    "target_velocity_y",
    "target_height_velocity",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp_ms(row: TrackSequenceObservation | Mapping[str, Any]) -> float:
    return float(row.timestamp_ms if isinstance(row, TrackSequenceObservation) else row["timestamp_ms"])


def _bbox(row: TrackSequenceObservation | Mapping[str, Any]) -> Sequence[float]:
    return row.bbox if isinstance(row, TrackSequenceObservation) else row["bbox"]


def _frame_size(row: TrackSequenceObservation | Mapping[str, Any]) -> Sequence[float]:
    return row.frame_size if isinstance(row, TrackSequenceObservation) else row["frame_size"]


def bbox_state(
    row: TrackSequenceObservation | Mapping[str, Any],
) -> tuple[float, float, float, float, float]:
    x1, y1, x2, y2 = (float(value) for value in _bbox(row))
    width_px, height_px = (float(value) for value in _frame_size(row))
    frame_width = max(1.0, width_px)
    frame_height = max(1.0, height_px)
    width = max(0.0, x2 - x1) / frame_width
    height = max(0.0, y2 - y1) / frame_height
    return (
        (x1 + x2) * 0.5 / frame_width,
        (y1 + y2) * 0.5 / frame_height,
        width,
        height,
        y2 / frame_height,
    )


def edge_velocity(
    rows: Sequence[TrackSequenceObservation | Mapping[str, Any]],
    *,
    at_end: bool,
) -> tuple[float, float, float]:
    if len(rows) < 2:
        return (0.0, 0.0, 0.0)
    left, right = (rows[-2], rows[-1]) if at_end else (rows[0], rows[1])
    delta_s = (_timestamp_ms(right) - _timestamp_ms(left)) / 1_000.0
    if delta_s <= 1e-9:
        return (0.0, 0.0, 0.0)
    left_state = bbox_state(left)
    right_state = bbox_state(right)
    return (
        (right_state[0] - left_state[0]) / delta_s,
        (right_state[1] - left_state[1]) / delta_s,
        (right_state[3] - left_state[3]) / delta_s,
    )


def tracklet_vector(
    source_rows: Sequence[TrackSequenceObservation | Mapping[str, Any]],
    target_rows: Sequence[TrackSequenceObservation | Mapping[str, Any]],
    *,
    decision_ms: float,
) -> list[float]:
    if not source_rows or not target_rows:
        raise ValueError("tracklet pair requires source and target observations")
    source_rows = sorted(source_rows, key=_timestamp_ms)
    target_rows = sorted(target_rows, key=_timestamp_ms)
    source_last = source_rows[-1]
    target_first = target_rows[0]
    source_state = bbox_state(source_last)
    target_state = bbox_state(target_first)
    source_velocity = edge_velocity(source_rows, at_end=True)
    target_velocity = edge_velocity(target_rows, at_end=False)
    source_last_ms = _timestamp_ms(source_last)
    target_birth_ms = _timestamp_ms(target_first)
    source_first_ms = _timestamp_ms(source_rows[0])
    return [
        (source_last_ms - target_birth_ms) / 1_000.0,
        (float(decision_ms) - source_last_ms) / 1_000.0,
        (source_last_ms - source_first_ms) / 1_000.0,
        *source_state,
        *source_velocity,
        *target_state,
        *target_velocity,
    ]


@dataclass(frozen=True, slots=True)
class LinearPairScorer:
    fields: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    weight: tuple[float, ...]
    bias: float
    metadata: Mapping[str, Any]
    sha256: str

    def __post_init__(self) -> None:
        width = len(TRACKLET_FIELDS)
        if self.fields != TRACKLET_FIELDS:
            raise ValueError("Passage pair scorer feature contract mismatch")
        if not (
            len(self.center) == len(self.scale) == len(self.weight) == width
        ):
            raise ValueError("Passage pair scorer parameter width mismatch")
        if any(not math.isfinite(value) for value in (*self.center, *self.scale, *self.weight, self.bias)):
            raise ValueError("Passage pair scorer contains non-finite parameters")
        if any(abs(value) <= 1e-12 for value in self.scale):
            raise ValueError("Passage pair scorer scale must be non-zero")

    def score(self, vector: Sequence[float]) -> float:
        if len(vector) != len(self.fields):
            raise ValueError("Passage pair vector width mismatch")
        return float(
            sum(
                ((float(value) - center) / scale) * weight
                for value, center, scale, weight in zip(
                    vector,
                    self.center,
                    self.scale,
                    self.weight,
                    strict=True,
                )
            )
            + self.bias
        )


def load_active_residual_scorer(
    path: str | Path,
    *,
    parent_model_sha256: str,
    proposer_model_sha256: str,
    start_observe_seconds: float,
    target_role: str = "outside",
) -> LinearPairScorer:
    target = Path(path).expanduser().resolve()
    payload = json.loads(target.read_text(encoding="utf-8-sig"))
    scorer = payload.get("scorer")
    metadata = payload.get("metadata")
    if not isinstance(scorer, Mapping) or not isinstance(metadata, Mapping):
        raise ValueError("Passage active-residual scorer receipt is invalid")
    if metadata.get("data_origin") != "synthetic_only":
        raise ValueError("Passage active-residual scorer must be synthetic-only")
    if metadata.get("proposal_mode") != "active-residual-gate":
        raise ValueError("Passage scorer is not an active-residual gate")
    if target_role not in {"inside", "outside"}:
        raise ValueError(f"unsupported Passage active-residual target role: {target_role!r}")
    source_role = "inside" if target_role == "outside" else "outside"
    if str(metadata.get("target_role", "outside")) != target_role:
        raise ValueError("Passage scorer target role does not match the runtime")
    if str(metadata.get("source_role", source_role)) != source_role:
        raise ValueError("Passage scorer source role does not match the runtime")
    if str(metadata.get("parent_model_sha256", "")).lower() != parent_model_sha256.lower():
        raise ValueError("Passage scorer is bound to a different parent model")
    if (
        str(metadata.get("rolling_proposer_model_sha256", "")).lower()
        != proposer_model_sha256.lower()
    ):
        raise ValueError("Passage scorer is bound to a different residual proposer")
    if abs(float(metadata.get("rolling_start_observe_seconds", -1.0)) - float(start_observe_seconds)) > 1e-9:
        raise ValueError("Passage scorer residual horizon does not match the proposer")
    return LinearPairScorer(
        fields=tuple(str(value) for value in scorer.get("fields", ())),
        center=tuple(float(value) for value in scorer.get("center", ())),
        scale=tuple(float(value) for value in scorer.get("scale", ())),
        weight=tuple(float(value) for value in scorer.get("weight", ())),
        bias=float(scorer.get("bias", 0.0)),
        metadata=dict(metadata),
        sha256=_sha256(target),
    )
