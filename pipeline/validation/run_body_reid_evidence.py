"""Spent-data Body ReID evidence harness.

This is intentionally separate from passage research. It compares the current
CPU soft-recovery floor with PersonViT on explicitly declared spent recordings.
It refuses blind/prospective inputs, hash-binds every input, never writes raw
identity labels, and never chooses a production PersonViT threshold.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.person.archive.personvit_encoder import PersonViTEncoder
from smartcampus.runtime.appearance_identity import (
    MIN_COLOR_SIMILARITY,
    MIN_PIXEL_SIMILARITY,
    MIN_RECOVERY_SCORE,
    AppearanceIdentityRecovery,
    _geometry_score,
    appearance_similarity,
    extract_body_appearance,
)
from smartcampus.types import PersonTrack

DEFAULT_PLAN = Path("pipeline/validation/body_reid_evidence_plan.json")
DEFAULT_OUTPUT = Path("output/validation/body_reid_evidence.json")
FORBIDDEN = (
    "output/passage_validation",
    "prospective",
    "untouched",
    "unexhausted",
    "validation_audit",
)


@dataclass(frozen=True, slots=True)
class SessionSpec:
    session_id: str
    samples_path: Path
    videos: Mapping[str, Path]
    evidence_role: str


@dataclass(frozen=True, slots=True)
class Observation:
    session_id: str
    camera: str
    sample_index: int
    timestamp_ms: float
    track_id: int
    label: str
    bbox: tuple[int, int, int, int]
    frame_size: tuple[int, int]
    confidence: float


@dataclass(frozen=True, slots=True)
class Fragment:
    session_id: str
    camera: str
    source_index: int
    source_track: int
    source_label: str
    source_ts: float
    source_box: tuple[int, int, int, int]
    source_size: tuple[int, int]
    retired_ts: float
    candidate_index: int
    candidate_track: int
    candidate_ts: float
    candidate_box: tuple[int, int, int, int]
    candidate_size: tuple[int, int]
    candidate_confidence: float
    blocked_labels: tuple[str, ...]
    future_label: str | None

    @property
    def truth(self) -> str:
        if self.future_label is None:
            return "unlabelled"
        return "same" if self.future_label == self.source_label else "different"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_path(path: Path) -> None:
    normalized = path.as_posix().lower()
    if any(part in normalized for part in FORBIDDEN):
        raise ValueError(f"Body ReID harness refuses blind/prospective input: {path}")


def _input_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate.resolve()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def load_plan(path: Path) -> tuple[Mapping[str, Any], tuple[SessionSpec, ...]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping) or int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported Body ReID evidence plan")
    if payload.get("evidence_scope") != "spent_development_only":
        raise ValueError("Body ReID plan must declare spent_development_only")
    if bool(payload.get("qualification_eligible", False)):
        raise ValueError("development Body ReID harness cannot consume qualification evidence")
    sessions: list[SessionSpec] = []
    for item in payload.get("sessions") or ():
        if item.get("evidence_state") != "spent":
            raise ValueError("every Body ReID session must be explicitly marked spent")
        session_id = str(item.get("session_id") or "")
        samples = _input_path(str(item.get("samples_path") or ""))
        if not session_id or not samples.is_file():
            raise ValueError(f"invalid Body ReID samples input for {session_id or '<missing>'}")
        _safe_path(samples)
        videos: dict[str, Path] = {}
        for camera, raw in (item.get("videos") or {}).items():
            camera = str(camera).upper()
            video = _input_path(str(raw))
            if camera not in {"A", "B"} or not video.is_file():
                raise ValueError(f"invalid Body ReID video input: {camera} {video}")
            _safe_path(video)
            videos[camera] = video
        if not videos:
            raise ValueError(f"Body ReID session {session_id} has no videos")
        sessions.append(SessionSpec(session_id, samples, videos, str(item.get("evidence_role") or "spent")))
    if not sessions:
        raise ValueError("Body ReID evidence plan contains no sessions")
    return payload, tuple(sessions)


def read_samples(path: Path) -> list[Mapping[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL {path}:{line_no}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"expected JSON object {path}:{line_no}")
            rows.append(row)
    return rows


def hard_label(track: Mapping[str, Any]) -> str | None:
    if track.get("is_known") and track.get("decision_status") == "accepted":
        value = str(track.get("decision_label") or "").strip()
        return value or None
    return None


def timestamp_ms(sample: Mapping[str, Any], camera: str, track: Mapping[str, Any] | None = None) -> float:
    if track is not None and track.get("timestamp_ms") is not None:
        return float(track["timestamp_ms"])
    return float((sample.get(camera) or {}).get("captured_at_ns", 0)) / 1e6


def association_ambiguity_census(
    samples: Sequence[Mapping[str, Any]],
    cameras: Sequence[str],
    *,
    episode_gap_ms: float = 500.0,
    truth_window_ms: float = 2_500.0,
) -> Mapping[str, int]:
    """Count real tracker-ambiguity evidence without serializing identity labels.

    Learned ReID is only interesting to the current product when conservative
    tracking becomes ambiguous or fragments. Generic same/different appearance
    pairs cannot tell us whether a learned fallback fixes that event. This census
    therefore records whether the spent inputs actually contain ambiguity windows
    and whether later hard face evidence can score their physical lineage.
    """

    if episode_gap_ms <= 0.0 or truth_window_ms <= 0.0:
        raise ValueError("ambiguity census windows must be positive")

    track_rows = 0
    association_metadata_rows = 0
    ambiguous_track_rows = 0
    hard_events: dict[str, list[tuple[float, int, str]]] = {}
    ambiguous_times: dict[tuple[str, int], list[float]] = {}

    for sample in samples:
        for camera in cameras:
            tracks = (((sample.get("tracks") or {}).get(camera) or {}).get("tracks") or ())
            for track in tracks:
                if track.get("track_id") is None:
                    continue
                track_rows += 1
                track_id = int(track["track_id"])
                ts = timestamp_ms(sample, camera, track)
                label = hard_label(track)
                if label is not None:
                    hard_events.setdefault(camera, []).append((ts, track_id, label))
                association = track.get("track_association")
                if not isinstance(association, Mapping):
                    continue
                association_metadata_rows += 1
                if bool(association.get("ambiguous")):
                    ambiguous_track_rows += 1
                    ambiguous_times.setdefault((camera, track_id), []).append(ts)

    episodes: list[tuple[str, int, float, float]] = []
    for (camera, track_id), values in sorted(ambiguous_times.items()):
        ordered = sorted(values)
        start = previous = ordered[0]
        for value in ordered[1:]:
            if value - previous > episode_gap_ms:
                episodes.append((camera, track_id, start, previous))
                start = value
            previous = value
        episodes.append((camera, track_id, start, previous))

    episodes_with_pre_hard = 0
    episodes_without_pre_hard = 0
    same_identity_face_reconfirmed_any_raw = 0
    same_identity_face_reconfirmed_same_raw = 0
    same_identity_face_reconfirmed_different_raw = 0
    same_raw_face_conflicts = 0
    episodes_without_identity_reconfirmation = 0

    for camera, track_id, start, end in episodes:
        camera_events = hard_events.get(camera, ())
        pre = [
            event
            for event in camera_events
            if event[1] == track_id and 0.0 <= start - event[0] <= truth_window_ms
        ]
        if not pre:
            episodes_without_pre_hard += 1
            continue
        episodes_with_pre_hard += 1
        source_label = max(pre, key=lambda item: item[0])[2]
        post = [
            event
            for event in camera_events
            if 0.0 <= event[0] - end <= truth_window_ms
        ]
        same_identity = [event for event in post if event[2] == source_label]
        if same_identity:
            same_identity_face_reconfirmed_any_raw += 1
            if any(event[1] == track_id for event in same_identity):
                same_identity_face_reconfirmed_same_raw += 1
            if any(event[1] != track_id for event in same_identity):
                same_identity_face_reconfirmed_different_raw += 1
        else:
            episodes_without_identity_reconfirmation += 1
        if any(event[1] == track_id and event[2] != source_label for event in post):
            same_raw_face_conflicts += 1

    return {
        "track_rows": track_rows,
        "association_metadata_rows": association_metadata_rows,
        "ambiguous_track_rows": ambiguous_track_rows,
        "ambiguity_episodes": len(episodes),
        "episodes_with_pre_ambiguity_hard_face": episodes_with_pre_hard,
        "episodes_without_pre_ambiguity_hard_face": episodes_without_pre_hard,
        "episodes_face_reconfirmed_same_identity_any_raw": same_identity_face_reconfirmed_any_raw,
        "episodes_face_reconfirmed_same_identity_same_raw": same_identity_face_reconfirmed_same_raw,
        "episodes_face_reconfirmed_same_identity_different_raw": same_identity_face_reconfirmed_different_raw,
        "episodes_same_raw_face_conflict": same_raw_face_conflicts,
        "episodes_without_identity_reconfirmation": episodes_without_identity_reconfirmation,
    }


def scale_box(box: Sequence[int | float], source: Sequence[int | float], destination: Sequence[int | float]) -> tuple[int, int, int, int]:
    sw, sh = (float(v) for v in source)
    dw, dh = (float(v) for v in destination)
    x1, y1, x2, y2 = (float(v) for v in box)
    return round(x1 * dw / max(1.0, sw)), round(y1 * dh / max(1.0, sh)), round(x2 * dw / max(1.0, sw)), round(y2 * dh / max(1.0, sh))


def collect_observations(session: SessionSpec, samples: Sequence[Mapping[str, Any]], interval_ms: float) -> list[Observation]:
    last: dict[tuple[str, str, int], float] = {}
    out: list[Observation] = []
    for index, sample in enumerate(samples):
        for camera in sorted(session.videos):
            block = ((sample.get("tracks") or {}).get(camera) or {})
            size = tuple(int(v) for v in (block.get("frame_size") or (1920, 1080)))
            for track in block.get("tracks") or ():
                label = hard_label(track)
                if label is None or track.get("track_id") is None or track.get("bbox") is None:
                    continue
                tid = int(track["track_id"])
                ts = timestamp_ms(sample, camera, track)
                key = camera, label, tid
                if key in last and ts - last[key] < interval_ms:
                    continue
                last[key] = ts
                out.append(Observation(session.session_id, camera, index, ts, tid, label, tuple(int(v) for v in track["bbox"]), (size[0], size[1]), float(track.get("confidence") or 0.0)))
    return out


def _future_label(samples: Sequence[Mapping[str, Any]], camera: str, track_id: int, start: int, start_ts: float) -> str | None:
    for sample in samples[start:]:
        for track in (((sample.get("tracks") or {}).get(camera) or {}).get("tracks") or ()):
            if int(track.get("track_id", -1)) != track_id:
                continue
            if timestamp_ms(sample, camera, track) - start_ts > 2500.0:
                return None
            label = hard_label(track)
            if label:
                return label
    return None


def collect_fragments(
    session: SessionSpec,
    samples: Sequence[Mapping[str, Any]],
) -> list[Fragment]:
    """Find short tracker breaks whose identity can be checked by later face evidence."""
    fragments: list[Fragment] = []
    for camera in sorted(session.videos):
        previous: dict[int, Mapping[str, Any]] = {}
        known_history: dict[int, tuple[int, Mapping[str, Any], str, float, tuple[int, int, int, int], tuple[int, int]]] = {}
        seen: set[int] = set()
        retired: list[tuple[int, Mapping[str, Any], str, float, tuple[int, int, int, int], tuple[int, int], float]] = []
        for index, sample in enumerate(samples):
            block = ((sample.get("tracks") or {}).get(camera) or {})
            size = tuple(int(v) for v in (block.get("frame_size") or (1920, 1080)))
            current = {
                int(track["track_id"]): track
                for track in (block.get("tracks") or ())
                if track.get("track_id") is not None and track.get("bbox") is not None
            }
            current_ts = timestamp_ms(sample, camera)
            for track_id, track in current.items():
                label = hard_label(track)
                if label:
                    known_history[track_id] = (
                        index,
                        track,
                        label,
                        timestamp_ms(sample, camera, track),
                        tuple(int(v) for v in track["bbox"]),
                        (size[0], size[1]),
                    )
            for track_id in previous:
                if track_id in current:
                    continue
                history = known_history.get(track_id)
                if history is not None:
                    retired.append(history + (current_ts,))
            retired = [item for item in retired if current_ts - item[6] <= 1_800.0]
            blocked_labels = tuple(
                sorted({label for track in current.values() if (label := hard_label(track))})
            )
            for track_id in (tid for tid in current if tid not in seen):
                track = current[track_id]
                if hard_label(track):
                    continue
                candidate_ts = timestamp_ms(sample, camera, track)
                candidate_box = tuple(int(v) for v in track["bbox"])
                for source in retired:
                    source_index, source_track, source_label, source_ts, source_box, source_size, retired_ts = source
                    if source_label in blocked_labels:
                        continue
                    if not -1_000.0 <= candidate_ts - retired_ts <= 1_800.0:
                        continue
                    if _geometry_score(source_box, candidate_box) is None:
                        continue
                    fragments.append(
                        Fragment(
                            session_id=session.session_id,
                            camera=camera,
                            source_index=source_index,
                            source_track=int(source_track["track_id"]),
                            source_label=source_label,
                            source_ts=source_ts,
                            source_box=source_box,
                            source_size=source_size,
                            retired_ts=retired_ts,
                            candidate_index=index,
                            candidate_track=track_id,
                            candidate_ts=candidate_ts,
                            candidate_box=candidate_box,
                            candidate_size=(size[0], size[1]),
                            candidate_confidence=float(track.get("confidence") or 0.0),
                            blocked_labels=blocked_labels,
                            future_label=_future_label(samples, camera, track_id, index, candidate_ts),
                        )
                    )
            seen.update(current)
            previous = current
    return fragments


def _read_frame(cap: cv2.VideoCapture, index: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"failed to read video frame {index}")
    return frame


def _person_track(track_id: int, bbox: tuple[int, int, int, int], confidence: float) -> PersonTrack:
    return PersonTrack(
        track_id=int(track_id),
        bbox=tuple(int(v) for v in bbox),
        confidence=float(confidence),
        class_id=0,
        class_name="person",
    )


def _xyxy_to_xywh(box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in box)
    return np.asarray([[(x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1]], dtype=np.float32)


def _distribution(values: Sequence[float]) -> Mapping[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    data = np.asarray(values, dtype=np.float64)
    return {
        "count": int(data.size),
        "min": float(np.min(data)),
        "p25": float(np.quantile(data, 0.25)),
        "median": float(np.median(data)),
        "p75": float(np.quantile(data, 0.75)),
        "max": float(np.max(data)),
    }


def _rank_probability(positives: Sequence[float], negatives: Sequence[float]) -> float | None:
    """Threshold-free probability that a random positive outranks a negative."""
    if not positives or not negatives:
        return None
    wins = 0.0
    total = 0
    for positive in positives:
        for negative in negatives:
            total += 1
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / total


def _personvit_similarity(
    encoder: PersonViTEncoder | None,
    source_frame: np.ndarray,
    source_box: tuple[int, int, int, int],
    candidate_frame: np.ndarray,
    candidate_box: tuple[int, int, int, int],
) -> float | None:
    if encoder is None:
        return None
    first = np.asarray(encoder(source_frame, _xyxy_to_xywh(source_box))[0], dtype=np.float32)
    second = np.asarray(encoder(candidate_frame, _xyxy_to_xywh(candidate_box))[0], dtype=np.float32)
    return float(np.clip(first @ second, -1.0, 1.0))


def evaluate_fragment(
    fragment: Fragment,
    *,
    video_path: Path,
    encoder: PersonViTEncoder | None,
) -> Mapping[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open Body ReID video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_frame = _read_frame(cap, fragment.source_index)
        candidate_frame = _read_frame(cap, fragment.candidate_index)
    finally:
        cap.release()
    source_box = scale_box(fragment.source_box, fragment.source_size, (width, height))
    candidate_box = scale_box(fragment.candidate_box, fragment.candidate_size, (width, height))

    recovery = AppearanceIdentityRecovery(enabled=True)
    recovery.note_active_tracks({fragment.source_track}, timestamp_ms=fragment.source_ts)
    recovery.remember_verified(
        _person_track(fragment.source_track, source_box, 1.0),
        source_frame,
        timestamp_ms=fragment.source_ts,
    )
    recovery.retire_verified(
        track_id=fragment.source_track,
        label=fragment.source_label,
        bbox=source_box,
        timestamp_ms=fragment.retired_ts,
    )
    recovery.note_active_tracks({fragment.candidate_track}, timestamp_ms=fragment.candidate_ts)
    link = recovery.recover(
        _person_track(fragment.candidate_track, candidate_box, fragment.candidate_confidence),
        candidate_frame,
        timestamp_ms=fragment.candidate_ts,
        blocked_labels=set(fragment.blocked_labels),
    )
    return {
        "session_id": fragment.session_id,
        "camera": fragment.camera,
        "source_sample_index": fragment.source_index,
        "candidate_sample_index": fragment.candidate_index,
        "source_track_id": fragment.source_track,
        "candidate_track_id": fragment.candidate_track,
        "gap_ms": float(fragment.candidate_ts - fragment.retired_ts),
        "truth_relation": fragment.truth,
        "cpu_recovery_linked": link is not None,
        "cpu_recovery_score": None if link is None else float(link.confidence),
        "personvit_similarity": _personvit_similarity(
            encoder, source_frame, source_box, candidate_frame, candidate_box
        ),
    }


@dataclass(frozen=True, slots=True)
class PairCandidate:
    relation: str
    source: Observation
    candidate: Observation

    @property
    def same_person(self) -> bool:
        return self.source.label == self.candidate.label


def _normalized_box(observation: Observation) -> tuple[int, int, int, int]:
    return scale_box(observation.bbox, observation.frame_size, (1_000, 1_000))


def collect_pair_candidates(
    observations: Sequence[Observation],
    *,
    max_per_relation: int,
) -> list[PairCandidate]:
    """Build deterministic labelled pairs without using labels as model input."""
    if max_per_relation <= 0:
        return []
    ordered = sorted(
        observations,
        key=lambda item: (
            item.session_id,
            item.camera,
            item.label,
            item.track_id,
            item.timestamp_ms,
        ),
    )
    by_track: dict[tuple[str, str, str, int], list[Observation]] = {}
    by_session_camera_label: dict[tuple[str, str, str], list[Observation]] = {}
    by_session_label_camera: dict[tuple[str, str, str], list[Observation]] = {}
    for observation in ordered:
        by_track.setdefault(
            (observation.session_id, observation.camera, observation.label, observation.track_id),
            [],
        ).append(observation)
        by_session_camera_label.setdefault(
            (observation.session_id, observation.camera, observation.label),
            [],
        ).append(observation)
        by_session_label_camera.setdefault(
            (observation.session_id, observation.label, observation.camera),
            [],
        ).append(observation)

    buckets: dict[str, list[PairCandidate]] = {
        "same_label_same_track": [],
        "same_label_different_track": [],
        "same_label_cross_camera": [],
        "different_label_same_camera": [],
        "different_label_cross_camera": [],
    }

    # Adjacent sampled observations stay inside the short recovery regime. This
    # avoids unfairly asking the cheap CPU cue to solve arbitrary long-gap ReID.
    for group in by_track.values():
        for source, candidate in zip(group, group[1:]):
            if len(buckets["same_label_same_track"]) >= max_per_relation:
                break
            buckets["same_label_same_track"].append(
                PairCandidate("same_label_same_track", source, candidate)
            )

    # Different tracker IDs with later hard face agreement are the closest
    # metadata-only proxy for fragmentation when the exact disappearance event
    # itself was not preserved with independent truth.
    for group in by_session_camera_label.values():
        first_by_track: dict[int, Observation] = {}
        for observation in group:
            first_by_track.setdefault(observation.track_id, observation)
        reps = list(first_by_track.values())
        for index, source in enumerate(reps):
            for candidate in reps[index + 1 :]:
                if len(buckets["same_label_different_track"]) >= max_per_relation:
                    break
                buckets["same_label_different_track"].append(
                    PairCandidate("same_label_different_track", source, candidate)
                )

    # Reuse hard face truth across the two installed viewpoints. Pair each
    # sampled A observation with the nearest B observation from the same session
    # and identity, then cap deterministically.
    session_labels = sorted({(item.session_id, item.label) for item in ordered})
    for session_id, label in session_labels:
        camera_groups = {
            camera: by_session_label_camera.get((session_id, label, camera), [])
            for camera in ("A", "B")
        }
        if not camera_groups["A"] or not camera_groups["B"]:
            continue
        for source in camera_groups["A"]:
            if len(buckets["same_label_cross_camera"]) >= max_per_relation:
                break
            candidate = min(
                camera_groups["B"],
                key=lambda item: abs(item.timestamp_ms - source.timestamp_ms),
            )
            buckets["same_label_cross_camera"].append(
                PairCandidate("same_label_cross_camera", source, candidate)
            )

    # Different-person negatives may come from different spent sessions. Their
    # timestamps are never interpreted as one timeline. Same-camera negatives
    # must still pass the production geometry pre-gate after normalization.
    for index, source in enumerate(ordered):
        for candidate in ordered[index + 1 :]:
            if source.label == candidate.label:
                continue
            if source.camera == candidate.camera:
                if len(buckets["different_label_same_camera"]) >= max_per_relation:
                    continue
                if _geometry_score(
                    _normalized_box(source),
                    _normalized_box(candidate),
                ) is None:
                    continue
                buckets["different_label_same_camera"].append(
                    PairCandidate("different_label_same_camera", source, candidate)
                )
            else:
                if len(buckets["different_label_cross_camera"]) >= max_per_relation:
                    continue
                buckets["different_label_cross_camera"].append(
                    PairCandidate("different_label_cross_camera", source, candidate)
                )
            if (
                len(buckets["different_label_same_camera"]) >= max_per_relation
                and len(buckets["different_label_cross_camera"]) >= max_per_relation
            ):
                break

    return [pair for relation in buckets for pair in buckets[relation]]


class VideoFrameStore:
    def __init__(self, paths: Mapping[tuple[str, str], Path]) -> None:
        self.paths = dict(paths)
        self._captures: dict[Path, cv2.VideoCapture] = {}
        self._sizes: dict[Path, tuple[int, int]] = {}

    def read(self, observation: Observation) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        path = self.paths[(observation.session_id, observation.camera)]
        cap = self._captures.get(path)
        if cap is None:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"failed to open Body ReID video: {path}")
            self._captures[path] = cap
            self._sizes[path] = (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
        frame = _read_frame(cap, observation.sample_index)
        box = scale_box(observation.bbox, observation.frame_size, self._sizes[path])
        return frame, box

    def close(self) -> None:
        for cap in self._captures.values():
            cap.release()
        self._captures.clear()
        self._sizes.clear()


def evaluate_pair(
    pair: PairCandidate,
    *,
    store: VideoFrameStore,
    encoder: PersonViTEncoder | None,
) -> Mapping[str, Any]:
    source_frame, source_box = store.read(pair.source)
    candidate_frame, candidate_box = store.read(pair.candidate)
    same_camera = pair.source.camera == pair.candidate.camera
    if not same_camera:
        geometry = None
    elif pair.source.session_id == pair.candidate.session_id:
        geometry = _geometry_score(source_box, candidate_box)
    else:
        # Cross-session negatives can come from recordings with different frame
        # resolutions. Compare normalized geometry so the CPU pre-gate is judged
        # as it would be within one fixed-camera runtime, not in mixed pixel units.
        geometry = _geometry_score(_normalized_box(pair.source), _normalized_box(pair.candidate))
    pixel_similarity = None
    color_similarity = None
    cpu_score = None
    cpu_accept = False
    if geometry is not None:
        first = extract_body_appearance(source_frame, source_box)
        second = extract_body_appearance(candidate_frame, candidate_box)
        if first is not None and second is not None:
            pixel_similarity, color_similarity = appearance_similarity(first, second)
            position_score, scale_score = geometry
            appearance_score = 0.45 * pixel_similarity + 0.55 * color_similarity
            cpu_score = 0.82 * appearance_score + 0.12 * position_score + 0.06 * scale_score
            cpu_accept = bool(
                pixel_similarity >= MIN_PIXEL_SIMILARITY
                and color_similarity >= MIN_COLOR_SIMILARITY
                and cpu_score >= MIN_RECOVERY_SCORE
            )
    gap_ms = (
        float(pair.candidate.timestamp_ms - pair.source.timestamp_ms)
        if pair.source.session_id == pair.candidate.session_id
        else None
    )
    return {
        "relation": pair.relation,
        "truth_relation": "same" if pair.same_person else "different",
        "same_camera": same_camera,
        "source_session_id": pair.source.session_id,
        "candidate_session_id": pair.candidate.session_id,
        "source_camera": pair.source.camera,
        "candidate_camera": pair.candidate.camera,
        "source_sample_index": pair.source.sample_index,
        "candidate_sample_index": pair.candidate.sample_index,
        "source_track_id": pair.source.track_id,
        "candidate_track_id": pair.candidate.track_id,
        "gap_ms": gap_ms,
        "cpu_pair_pixel_similarity": pixel_similarity,
        "cpu_pair_color_similarity": color_similarity,
        "cpu_pair_score": cpu_score,
        "cpu_pair_gate_would_accept": cpu_accept,
        "personvit_similarity": _personvit_similarity(
            encoder,
            source_frame,
            source_box,
            candidate_frame,
            candidate_box,
        ),
    }


def run_evidence(
    *,
    plan_path: Path,
    model_path: Path | None,
    run_personvit: bool = True,
) -> Mapping[str, Any]:
    plan_path = _input_path(plan_path)
    plan, sessions = load_plan(plan_path)
    resolved_model: Path | None = None
    if run_personvit:
        if model_path is None:
            raise ValueError("PersonViT evaluation requires a model path")
        resolved_model = _input_path(model_path)
        if not resolved_model.is_file():
            raise FileNotFoundError(resolved_model)
        _safe_path(resolved_model)

    interval_ms = float(plan.get("observation_interval_ms", 250.0))
    if interval_ms <= 0.0:
        raise ValueError("observation_interval_ms must be positive")
    max_pairs_per_relation = int(plan.get("max_pairs_per_relation", 24))
    if not 1 <= max_pairs_per_relation <= 256:
        raise ValueError("max_pairs_per_relation must be between 1 and 256")

    encoder = PersonViTEncoder(resolved_model) if resolved_model is not None else None
    fragment_rows: list[Mapping[str, Any]] = []
    input_rows: list[Mapping[str, Any]] = []
    ambiguity_censuses: list[Mapping[str, int]] = []
    observations: list[Observation] = []
    video_paths: dict[tuple[str, str], Path] = {}

    for session in sessions:
        samples = read_samples(session.samples_path)
        session_fragments = collect_fragments(session, samples)
        session_observations = collect_observations(session, samples, interval_ms)
        session_ambiguity = association_ambiguity_census(samples, sorted(session.videos))
        ambiguity_censuses.append(session_ambiguity)
        observations.extend(session_observations)
        for camera, path in session.videos.items():
            video_paths[(session.session_id, camera)] = path
        input_rows.append(
            {
                "session_id": session.session_id,
                "evidence_role": session.evidence_role,
                "samples_path": _display_path(session.samples_path),
                "samples_sha256": sha256(session.samples_path),
                "videos": {
                    camera: {"path": _display_path(path), "sha256": sha256(path)}
                    for camera, path in sorted(session.videos.items())
                },
                "sample_rows": len(samples),
                "face_verified_observations": len(session_observations),
                "short_fragment_candidates": len(session_fragments),
                "association_ambiguity_census": dict(session_ambiguity),
            }
        )
        for fragment in session_fragments:
            fragment_rows.append(
                evaluate_fragment(
                    fragment,
                    video_path=session.videos[fragment.camera],
                    encoder=encoder,
                )
            )

    pair_candidates = collect_pair_candidates(
        observations,
        max_per_relation=max_pairs_per_relation,
    )
    store = VideoFrameStore(video_paths)
    try:
        pair_rows = [
            evaluate_pair(pair, store=store, encoder=encoder)
            for pair in pair_candidates
        ]
    finally:
        store.close()

    labelled_fragments = [
        row for row in fragment_rows if row["truth_relation"] != "unlabelled"
    ]
    same_fragments = [
        row for row in labelled_fragments if row["truth_relation"] == "same"
    ]
    different_fragments = [
        row for row in labelled_fragments if row["truth_relation"] == "different"
    ]
    same_pair_rows = [row for row in pair_rows if row["truth_relation"] == "same"]
    different_pair_rows = [
        row for row in pair_rows if row["truth_relation"] == "different"
    ]

    personvit_same = [
        float(value)
        for row in same_fragments + same_pair_rows
        if (value := row.get("personvit_similarity")) is not None
    ]
    personvit_different = [
        float(value)
        for row in different_fragments + different_pair_rows
        if (value := row.get("personvit_similarity")) is not None
    ]
    pair_relations = sorted({str(row["relation"]) for row in pair_rows})
    personvit_by_relation = {
        relation: _distribution(
            [
                float(value)
                for row in pair_rows
                if row["relation"] == relation
                and (value := row.get("personvit_similarity")) is not None
            ]
        )
        for relation in pair_relations
    }
    cpu_gate_by_relation = {
        relation: {
            "eligible": sum(
                row["relation"] == relation and row.get("cpu_pair_score") is not None
                for row in pair_rows
            ),
            "accepted": sum(
                row["relation"] == relation and bool(row["cpu_pair_gate_would_accept"])
                for row in pair_rows
            ),
        }
        for relation in pair_relations
    }
    distinct_truth_labels = len({observation.label for observation in observations})
    cpu_same_linked = sum(bool(row["cpu_recovery_linked"]) for row in same_fragments)
    cpu_different_linked = sum(
        bool(row["cpu_recovery_linked"]) for row in different_fragments
    )
    cpu_different_pair_accepts = sum(
        bool(row["cpu_pair_gate_would_accept"])
        for row in different_pair_rows
        if row["same_camera"]
    )
    ambiguity_keys = tuple(ambiguity_censuses[0]) if ambiguity_censuses else ()
    ambiguity_summary = {
        key: sum(int(census.get(key, 0)) for census in ambiguity_censuses)
        for key in ambiguity_keys
    }

    metadata = {} if encoder is None else encoder.metadata
    personvit_report: Mapping[str, Any] = {
        "evaluated": encoder is not None,
        "model_path": None if resolved_model is None else _display_path(resolved_model),
        "model_sha256": None if resolved_model is None else sha256(resolved_model),
        "runtime_metadata": metadata,
        "threshold_selected": False,
    }
    return {
        "schema_version": 1,
        "mode": "spent_body_reid_evidence",
        "qualification_eligible": False,
        "plan": {"path": _display_path(plan_path), "sha256": sha256(plan_path)},
        "personvit": personvit_report,
        "inputs": input_rows,
        "summary": {
            "sessions": len(sessions),
            "distinct_hard_identity_truth_groups": distinct_truth_labels,
            "face_verified_observations": len(observations),
            "fragment_candidates": len(fragment_rows),
            "labelled_fragments": len(labelled_fragments),
            "same_person_fragments": len(same_fragments),
            "different_person_fragments": len(different_fragments),
            "unlabelled_fragments": len(fragment_rows) - len(labelled_fragments),
            "pair_counts": {
                relation: sum(row["relation"] == relation for row in pair_rows)
                for relation in pair_relations
            },
            "cpu_same_person_fragments_recovered": cpu_same_linked,
            "cpu_different_person_fragments_linked": cpu_different_linked,
            "cpu_different_person_same_camera_pair_gate_accepts": cpu_different_pair_accepts,
            "cpu_pair_gate_by_relation": cpu_gate_by_relation,
            "personvit_similarity_by_relation": personvit_by_relation,
            "personvit_same_similarity": _distribution(personvit_same),
            "personvit_different_similarity": _distribution(personvit_different),
            "personvit_rank_probability": _rank_probability(
                personvit_same,
                personvit_different,
            ),
            "association_ambiguity_census": ambiguity_summary,
            "evidence_shape": {
                "has_multiple_identities": distinct_truth_labels >= 2,
                "has_same_person_pairs": bool(same_pair_rows or same_fragments),
                "has_different_person_pairs": bool(different_pair_rows or different_fragments),
                "has_cross_camera_same_person_pairs": any(
                    row["relation"] == "same_label_cross_camera" for row in pair_rows
                ),
                "has_labelled_fragment_truth": bool(labelled_fragments),
                "has_tracker_ambiguity_episodes": bool(
                    ambiguity_summary.get("ambiguity_episodes", 0)
                ),
                "has_face_reconfirmed_ambiguity_truth": bool(
                    ambiguity_summary.get(
                        "episodes_face_reconfirmed_same_identity_any_raw", 0
                    )
                ),
            },
        },
        "fragment_results": fragment_rows,
        "pair_results": pair_rows,
        "limitations": [
            "This report uses already-spent development evidence and is never qualification evidence.",
            "Hard enrolled identity is used only as retrospective truth; raw identity labels are not written to this report.",
            "Pairwise stability/separation evidence is diagnostic and does not replace labelled fragmentation or tracker-ambiguity recovery tests.",
            "A learned ambiguity fallback cannot be promoted without real ambiguity episodes that have independent later face truth; generic pair similarity is not a substitute.",
            "PersonViT similarity is diagnostic only. This harness does not select or tune a production threshold.",
            "Cross-session different-person pairs test appearance false-merge pressure; their timestamps are intentionally not treated as one physical timeline.",
            "Jetson TensorRT whole-system latency, power, thermals, and scheduler tails require a separate target-device qualification before promotion.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument(
        "--skip-personvit",
        action="store_true",
        help="Run metadata/CPU evidence only; useful for a fast harness smoke test.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_evidence(
        plan_path=args.plan,
        model_path=args.model,
        run_personvit=not args.skip_personvit,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
