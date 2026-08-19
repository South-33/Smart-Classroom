"""Historical learned-passage research support.

Production passage is model-free and does not import this module. Keep it only
for reproducing the retired synthetic/ONNX motion experiments.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .passage import MotionEvidence, MotionState, TrackObservation


MOTION_LABELS: tuple[MotionState, ...] = (
    "approach_handoff",
    "emerge_handoff",
    "pass_by",
    "retreat",
    "wait",
    "other",
    "uncertain",
)
FEATURE_VERSION = 2
# The final feature is an explicit valid-observation flag.  A zero-filled
# resample slot is otherwise indistinguishable from a real observation near
# the top-left corner with no visible pose.
FEATURE_SIZE = 15


def observation_features(observation: TrackObservation) -> np.ndarray:
    """Return camera-normalized, model-stable features for one observation."""
    width, height = observation.frame_size
    x1, y1, x2, y2 = observation.bbox
    width = max(1, width)
    height = max(1, height)
    pose = observation.pose_keypoints or ()
    visible = [point for point in pose if len(point) >= 3 and point[2] >= 0.35]
    keypoint_ratio = len(visible) / max(1, len(pose) or 17)
    nose_visible = 1.0 if pose and len(pose) > 0 and pose[0][2] >= 0.35 else 0.0
    direction = (observation.pose_direction or "UNCERTAIN").upper()
    return np.asarray(
        (
            ((x1 + x2) * 0.5) / width,
            ((y1 + y2) * 0.5) / height,
            max(0, x2 - x1) / width,
            max(0, y2 - y1) / height,
            0.0,
            0.0,
            keypoint_ratio,
            nose_visible,
            1.0 if direction == "FRONT" else 0.0,
            1.0 if direction == "AWAY" else 0.0,
            1.0 if direction in {"SIDE", "CAMERA LEFT", "CAMERA RIGHT"} else 0.0,
            0.0 if observation.doorway_position is None else observation.doorway_position,
            0.0 if observation.doorway_position is None else 1.0,
            1.0 if observation.camera_role == "inside" else 0.0,
            1.0,
        ),
        dtype=np.float32,
    )


@dataclass(slots=True)
class TrackFeatureBuffer:
    sequence_seconds: float = 4.0
    sample_hz: float = 15.0
    _items: dict[tuple[str, int], deque[TrackObservation]] = field(default_factory=dict)

    @property
    def sequence_length(self) -> int:
        return max(2, round(self.sequence_seconds * self.sample_hz))

    def observe(self, observation: TrackObservation) -> np.ndarray:
        key = (observation.slot_id, observation.track_id)
        self.prune(observation.timestamp_ms)
        history = self._items.get(key)
        # A reused tracker ID is a new subject, not a continuation of a
        # minutes-old track.  Keep short occlusions, but never bridge a long
        # absence with stale motion evidence.
        if history is None or (
            history
            and observation.timestamp_ms - history[-1].timestamp_ms
            > self.max_track_gap_ms
        ):
            history = deque()
            self._items[key] = history
        history.append(observation)
        cutoff = observation.timestamp_ms - self.sequence_seconds * 1000.0 * 1.5
        while history and history[0].timestamp_ms < cutoff:
            history.popleft()
        return self._resample(history, observation.timestamp_ms)

    def discard_missing(self, active: Iterable[tuple[str, int]]) -> None:
        active_keys = set(active)
        self._items = {
            key: history for key, history in self._items.items() if key in active_keys
        }

    @property
    def max_track_gap_ms(self) -> float:
        """Largest continuity gap allowed for one camera-local tracker identifier."""
        return min(2_000.0, self.sequence_seconds * 1_000.0)

    @property
    def retention_ms(self) -> float:
        """Bound inactive history for long-running engine processes."""
        return max(5_000.0, self.sequence_seconds * 1_000.0 * 2.0)

    def prune(self, now_ms: float) -> None:
        """Discard inactive tracks without relying on an external UI loop."""
        self._items = {
            key: history
            for key, history in self._items.items()
            if history and now_ms - history[-1].timestamp_ms <= self.retention_ms
        }

    def _resample(
        self,
        history: deque[TrackObservation],
        endpoint_ms: float,
    ) -> np.ndarray:
        output = np.zeros((self.sequence_length, FEATURE_SIZE), dtype=np.float32)
        step_ms = 1000.0 / self.sample_hz
        source = list(history)
        cursor = 0
        last: TrackObservation | None = None
        for index in range(self.sequence_length):
            target = endpoint_ms - step_ms * (self.sequence_length - 1 - index)
            while cursor < len(source) and source[cursor].timestamp_ms <= target:
                last = source[cursor]
                cursor += 1
            if last is None or target - last.timestamp_ms > step_ms * 1.5:
                continue
            output[index] = observation_features(last)
            if index and output[index - 1, -1] > 0.5:
                previous = output[index - 1]
                output[index, 4] = (output[index, 0] - previous[0]) * self.sample_hz
                output[index, 5] = (output[index, 1] - previous[1]) * self.sample_hz
        return output


class OnnxMotionClassifier:
    """Small CPU-only temporal classifier; model loading is optional."""

    def __init__(self, model_path: str | Path, *, sequence_seconds: float = 4.0, sample_hz: float = 15.0) -> None:
        import onnxruntime as ort

        path = Path(model_path).expanduser().resolve()
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Unsupported motion-model feature version")
        if tuple(metadata.get("labels") or ()) != MOTION_LABELS:
            raise ValueError("Motion-model labels do not match this runtime")
        self.temperature = float(metadata.get("temperature", 1.0))
        if not 0.0 < self.temperature <= 10.0:
            raise ValueError("Motion-model temperature must be within (0, 10]")
        self.buffer = TrackFeatureBuffer(sequence_seconds, sample_hz)
        self.session = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def classify(self, observations: Iterable[TrackObservation]) -> list[MotionEvidence]:
        prepared = list(observations)
        if not prepared:
            return []
        self.buffer.prune(max(item.timestamp_ms for item in prepared))
        windows = np.stack([self.buffer.observe(item) for item in prepared])
        logits = self.session.run(None, {self.input_name: windows})[0]
        probabilities = _softmax(
            np.asarray(logits, dtype=np.float32) / self.temperature
        )
        return [
            MotionEvidence(
                slot_id=observation.slot_id,
                camera_role=observation.camera_role,
                track_id=observation.track_id,
                timestamp_ms=observation.timestamp_ms,
                state=MOTION_LABELS[int(np.argmax(probability))],
                confidence=float(np.max(probability)),
                doorway_position=observation.doorway_position,
                identity_label=observation.identity_label,
                identity_confident=observation.identity_confident,
            )
            for observation, probability in zip(prepared, probabilities, strict=True)
        ]


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=1, keepdims=True)
