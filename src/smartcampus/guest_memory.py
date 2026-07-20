from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import threading

import numpy as np

from .config import GuestMemoryConfig
from .types import MatchResult
from .utils import cosine_similarity, json_ready_float_list, l2_normalize


GUEST_PROFILE_STATES = {"candidate", "usable", "stable", "resolved"}


@dataclass(slots=True)
class GuestSample:
    embedding: np.ndarray
    quality_score: float
    usefulness: float
    liveness_status: str
    liveness_score: float | None
    embedding_norm: float | None
    pose_bucket: str | None
    face_size: int | None
    frame_index: int
    timestamp_ms: float
    source_track_id: int


@dataclass(slots=True)
class GuestProfile:
    guest_id: str
    samples: list[GuestSample] = field(default_factory=list)
    created_at_ms: float = 0.0
    last_seen_ms: float = 0.0
    state: str = "candidate"
    strength: float = 0.0
    display_name: str | None = None
    needs: list[str] = field(default_factory=list)
    resolved_label: str | None = None
    resolved_at_ms: float | None = None

    @property
    def label(self) -> str:
        return self.display_name or self.guest_id

    @property
    def is_resolved(self) -> bool:
        return self.resolved_label is not None

    @property
    def centroid(self) -> np.ndarray | None:
        if not self.samples:
            return None
        weights = np.asarray([max(sample.usefulness, 0.05) for sample in self.samples], dtype=np.float32)
        embeddings = np.stack([sample.embedding for sample in self.samples])
        return l2_normalize(np.average(embeddings, axis=0, weights=weights))


@dataclass(slots=True)
class GuestMemoryDecision:
    label: str | None
    guest_id: str | None
    score: float | None
    status: str
    reason: str
    strength: float | None = None
    needs: list[str] = field(default_factory=list)


class GuestMemoryStore:
    def __init__(
        self,
        profiles: list[GuestProfile] | None = None,
        *,
        embedding_backend: str | None = None,
        next_guest_number: int = 1,
        config: GuestMemoryConfig | None = None,
        autosave_path: str | Path | None = None,
    ) -> None:
        self.profiles = profiles or []
        self.embedding_backend = embedding_backend
        self.next_guest_number = max(1, int(next_guest_number))
        self.config = config or GuestMemoryConfig()
        self.autosave_path = Path(autosave_path) if autosave_path is not None else None
        self._lock = threading.RLock()

    @classmethod
    def load(cls, path: str | Path, *, config: GuestMemoryConfig | None = None) -> "GuestMemoryStore":
        source = Path(path)
        if not source.exists():
            return cls(config=config)
        payload = json.loads(source.read_text(encoding="utf-8"))
        profiles: list[GuestProfile] = []
        for item in payload.get("profiles", []):
            samples = [
                GuestSample(
                    embedding=np.asarray(sample["embedding"], dtype=np.float32),
                    quality_score=float(sample.get("quality_score", 0.0)),
                    usefulness=float(sample.get("usefulness", sample.get("quality_score", 0.0))),
                    liveness_status=str(sample.get("liveness_status", "unknown")),
                    liveness_score=(
                        None if sample.get("liveness_score") is None else float(sample.get("liveness_score"))
                    ),
                    embedding_norm=None if sample.get("embedding_norm") is None else float(sample.get("embedding_norm")),
                    pose_bucket=sample.get("pose_bucket"),
                    face_size=None if sample.get("face_size") is None else int(sample.get("face_size")),
                    frame_index=int(sample.get("frame_index", -1)),
                    timestamp_ms=float(sample.get("timestamp_ms", 0.0)),
                    source_track_id=int(sample.get("source_track_id", -1)),
                )
                for sample in item.get("samples", [])
            ]
            profiles.append(
                GuestProfile(
                    guest_id=str(item["guest_id"]),
                    samples=samples,
                    created_at_ms=float(item.get("created_at_ms", 0.0)),
                    last_seen_ms=float(item.get("last_seen_ms", 0.0)),
                    state=str(item.get("state", "candidate")),
                    strength=float(item.get("strength", 0.0)),
                    display_name=item.get("display_name"),
                    needs=[str(need) for need in item.get("needs", [])],
                    resolved_label=item.get("resolved_label"),
                    resolved_at_ms=None if item.get("resolved_at_ms") is None else float(item.get("resolved_at_ms")),
                )
            )
        return cls(
            profiles=profiles,
            embedding_backend=payload.get("embedding_backend"),
            next_guest_number=int(payload.get("next_guest_number", 1)),
            config=config,
            autosave_path=source,
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_payload(), indent=2), encoding="utf-8")

    def to_payload(self) -> dict:
        with self._lock:
            return {
                "embedding_backend": self.embedding_backend,
                "next_guest_number": self.next_guest_number,
                "retention_minutes": self.config.retention_minutes,
                "profiles": [
                    {
                        "guest_id": profile.guest_id,
                        "display_name": profile.display_name,
                        "resolved_label": profile.resolved_label,
                        "resolved_at_ms": profile.resolved_at_ms,
                        "created_at_ms": profile.created_at_ms,
                        "last_seen_ms": profile.last_seen_ms,
                        "state": profile.state,
                        "strength": round(float(profile.strength), 4),
                        "needs": list(profile.needs),
                        "samples": [
                            {
                                "embedding": json_ready_float_list(sample.embedding),
                                "quality_score": round(float(sample.quality_score), 4),
                                "usefulness": round(float(sample.usefulness), 4),
                                "liveness_status": sample.liveness_status,
                                "liveness_score": sample.liveness_score,
                                "embedding_norm": sample.embedding_norm,
                                "pose_bucket": sample.pose_bucket,
                                "face_size": sample.face_size,
                                "frame_index": sample.frame_index,
                                "timestamp_ms": sample.timestamp_ms,
                                "source_track_id": sample.source_track_id,
                            }
                            for sample in profile.samples
                        ],
                    }
                    for profile in self.profiles
                ],
            }

    def ensure_backend(self, embedding_backend: str) -> bool:
        with self._lock:
            if self.embedding_backend is None:
                self.embedding_backend = embedding_backend
                return True
            return self.embedding_backend == embedding_backend

    def prune_expired(self, now_ms: float) -> None:
        if self.config.retention_minutes <= 0:
            return
        cutoff_ms = now_ms - (self.config.retention_minutes * 60_000.0)
        with self._lock:
            before = len(self.profiles)
            self.profiles = [profile for profile in self.profiles if profile.last_seen_ms >= cutoff_ms]
            if len(self.profiles) != before:
                self._autosave_locked()

    def match(self, embedding: np.ndarray, embedding_backend: str) -> MatchResult:
        with self._lock:
            if not self.config.enabled:
                return _empty_match("disabled")
            if not self.ensure_backend(embedding_backend):
                return _empty_match("incompatible_backend")
            if not self.profiles:
                return _empty_match("no_guest_memory")
            label_scores: dict[str, float] = {}
            for profile in self.profiles:
                if profile.is_resolved:
                    continue
                centroid = profile.centroid
                if centroid is None:
                    continue
                label_scores[profile.guest_id] = cosine_similarity(embedding, centroid)
            if not label_scores:
                return _empty_match("no_guest_memory")
            ranked = sorted(label_scores.items(), key=lambda item: item[1], reverse=True)
            best_label, best_score = ranked[0]
            second_label = ranked[1][0] if len(ranked) > 1 else None
            second_score = ranked[1][1] if len(ranked) > 1 else None
            margin = None if second_score is None else best_score - second_score
            accepted = (
                best_score >= self.config.assign_threshold
                and (margin is None or margin >= self.config.match_margin)
            )
            return MatchResult(
                best_label=best_label,
                best_score=best_score,
                second_label=second_label,
                second_score=second_score,
                score_margin=margin,
                accepted_label=best_label if accepted else None,
                is_known=accepted,
                status="accepted" if accepted else "below_threshold",
            )

    def remember(
        self,
        sample: GuestSample,
        *,
        embedding_backend: str,
        matched_guest_id: str | None = None,
    ) -> GuestMemoryDecision:
        with self._lock:
            if not self.config.enabled:
                return GuestMemoryDecision(None, None, None, "disabled", "Guest memory disabled")
            if not self.ensure_backend(embedding_backend):
                return GuestMemoryDecision(None, None, None, "rejected", "Guest memory backend mismatch")
            self.prune_expired(sample.timestamp_ms)
            if sample.usefulness < self.config.min_sample_usefulness:
                return GuestMemoryDecision(None, None, None, "rejected", "Guest sample usefulness too low")

            profile = self._find_profile(matched_guest_id) if matched_guest_id else None
            if profile is not None and profile.is_resolved:
                profile = None
            if profile is None and matched_guest_id:
                matched_guest_id = None

            if profile is None:
                match = self.match(sample.embedding, embedding_backend)
                if match.accepted_label is not None:
                    profile = self._find_profile(match.accepted_label)
                elif matched_guest_id is None:
                    profile = self._create_profile(sample.timestamp_ms)

            if profile is None:
                return GuestMemoryDecision(None, None, None, "rejected", "No guest profile available")

            score = None
            centroid = profile.centroid
            if centroid is not None:
                score = cosine_similarity(sample.embedding, centroid)
                if score < self.config.update_threshold:
                    return GuestMemoryDecision(
                        profile.label,
                        profile.guest_id,
                        score,
                        "held",
                        "Guest sample did not fit profile centroid",
                        profile.strength,
                        list(profile.needs),
                    )
                duplicate = _matching_duplicate(profile, sample, self.config.duplicate_similarity)
                if duplicate is not None:
                    profile.last_seen_ms = max(profile.last_seen_ms, sample.timestamp_ms)
                    if _should_replace_sample(duplicate, sample):
                        profile.samples = [existing for existing in profile.samples if existing is not duplicate]
                        profile.samples.append(sample)
                        self._refresh_profile(profile, sample.timestamp_ms)
                        self._autosave_locked()
                        return GuestMemoryDecision(
                            profile.label,
                            profile.guest_id,
                            score,
                            "updated",
                            _profile_update_reason(profile, "Replaced weaker duplicate guest sample"),
                            profile.strength,
                            list(profile.needs),
                        )
                    self._autosave_locked()
                    return GuestMemoryDecision(
                        profile.label,
                        profile.guest_id,
                        score,
                        "matched",
                        "Guest sample was a near-duplicate",
                        profile.strength,
                        list(profile.needs),
                    )

            profile.samples.append(sample)
            profile.last_seen_ms = max(profile.last_seen_ms, sample.timestamp_ms)
            self._refresh_profile(profile, sample.timestamp_ms)
            self._autosave_locked()
            return GuestMemoryDecision(
                profile.label,
                profile.guest_id,
                score,
                "updated",
                _profile_update_reason(profile, "Guest memory updated"),
                profile.strength,
                list(profile.needs),
            )

    def rename(self, guest_id: str, display_name: str) -> bool:
        with self._lock:
            profile = self._find_profile(guest_id)
            if profile is None:
                return False
            profile.display_name = display_name.strip() or None
            self._autosave_locked()
            return True

    def delete(self, guest_id: str) -> bool:
        with self._lock:
            for index, profile in enumerate(self.profiles):
                if profile.guest_id == guest_id:
                    del self.profiles[index]
                    self._autosave_locked()
                    return True
            return False

    def resolve(self, guest_id: str, label: str, timestamp_ms: float) -> bool:
        with self._lock:
            profile = self._find_profile(guest_id)
            if profile is None:
                return False
            self._resolve_profile_locked(profile, label, timestamp_ms)
            self._autosave_locked()
            return True

    def resolve_matching(
        self,
        embedding: np.ndarray,
        embedding_backend: str,
        label: str,
        timestamp_ms: float,
        *,
        threshold: float | None = None,
    ) -> str | None:
        with self._lock:
            if not self.ensure_backend(embedding_backend):
                return None
            threshold = self.config.assign_threshold if threshold is None else threshold
            best_profile: GuestProfile | None = None
            best_score: float | None = None
            for profile in self.profiles:
                if profile.is_resolved:
                    continue
                centroid = profile.centroid
                if centroid is None:
                    continue
                score = cosine_similarity(embedding, centroid)
                if best_score is None or score > best_score:
                    best_profile = profile
                    best_score = score
            if best_profile is None or best_score is None or best_score < threshold:
                return None
            self._resolve_profile_locked(best_profile, label, timestamp_ms)
            self._autosave_locked()
            return best_profile.guest_id

    def resolve_matching_all(
        self,
        embedding: np.ndarray,
        embedding_backend: str,
        label: str,
        timestamp_ms: float,
        *,
        threshold: float | None = None,
    ) -> list[str]:
        with self._lock:
            if not self.ensure_backend(embedding_backend):
                return []
            threshold = self.config.assign_threshold if threshold is None else threshold
            matches: list[tuple[float, GuestProfile]] = []
            for profile in self.profiles:
                if profile.is_resolved:
                    continue
                centroid = profile.centroid
                if centroid is None:
                    continue
                score = cosine_similarity(embedding, centroid)
                if score >= threshold:
                    matches.append((score, profile))
            if not matches:
                return []
            matches.sort(key=lambda item: item[0], reverse=True)
            resolved_ids: list[str] = []
            for _score, profile in matches:
                self._resolve_profile_locked(profile, label, timestamp_ms)
                resolved_ids.append(profile.guest_id)
            self._autosave_locked()
            return resolved_ids

    def clear(self) -> None:
        with self._lock:
            self.profiles.clear()
            self.next_guest_number = 1
            self._autosave_locked()

    def _autosave_locked(self) -> None:
        if self.autosave_path is not None:
            self.save(self.autosave_path)

    def _find_profile(self, guest_id: str | None) -> GuestProfile | None:
        if guest_id is None:
            return None
        for profile in self.profiles:
            if profile.guest_id == guest_id:
                return profile
        return None

    def _create_profile(self, timestamp_ms: float) -> GuestProfile:
        guest_id = f"Guest-{self.next_guest_number:04d}"
        self.next_guest_number += 1
        profile = GuestProfile(
            guest_id=guest_id,
            created_at_ms=timestamp_ms,
            last_seen_ms=timestamp_ms,
        )
        self.profiles.append(profile)
        return profile

    def _resolve_profile_locked(self, profile: GuestProfile, label: str, timestamp_ms: float) -> None:
        profile.resolved_label = label
        profile.resolved_at_ms = float(timestamp_ms)
        profile.last_seen_ms = max(profile.last_seen_ms, float(timestamp_ms))
        profile.state = "resolved"

    def _trim_profile(self, profile: GuestProfile) -> None:
        if len(profile.samples) <= self.config.max_samples_per_profile:
            return
        profile.samples = _select_profile_samples(profile.samples, self.config.max_samples_per_profile)

    def _refresh_profile(self, profile: GuestProfile, now_ms: float) -> None:
        self._trim_profile(profile)
        profile.strength = profile_strength(profile, self.config, now_ms=now_ms)
        profile.state = _state_for_profile(profile, self.config)
        profile.needs = profile_needs(profile, self.config)


def sample_usefulness(
    *,
    quality_score: float | None,
    detection_score: float,
    face_size: int | None,
    liveness_status: str,
    liveness_score: float | None,
    pose_bucket: str | None,
) -> float:
    quality = _clamp01(quality_score if quality_score is not None else 0.0)
    detection = _clamp01((detection_score - 0.30) / 0.70)
    size = _clamp01((float(face_size or 0) - 42.0) / 84.0)
    pose = _pose_score(pose_bucket)
    live = _liveness_score(liveness_status, liveness_score)
    return round(
        (0.40 * quality)
        + (0.15 * detection)
        + (0.15 * size)
        + (0.10 * pose)
        + (0.20 * live),
        4,
    )


def profile_strength(profile: GuestProfile, config: GuestMemoryConfig, *, now_ms: float) -> float:
    if not profile.samples:
        return 0.0
    usefulness = float(np.mean([sample.usefulness for sample in profile.samples]))
    count_component = min(1.0, len(profile.samples) / max(float(config.max_samples_per_profile), 1.0))
    diversity_component = _diversity_component(profile.samples)
    consistency_component = _consistency_component(profile)
    liveness_component = float(np.mean([_liveness_score(s.liveness_status, s.liveness_score) for s in profile.samples]))
    age_ms = max(0.0, now_ms - profile.last_seen_ms)
    retention_ms = max(config.retention_minutes * 60_000.0, 1.0)
    freshness_component = _clamp01(1.0 - (age_ms / retention_ms))
    return round(
        (35.0 * usefulness)
        + (20.0 * count_component)
        + (15.0 * diversity_component)
        + (15.0 * consistency_component)
        + (10.0 * liveness_component)
        + (5.0 * freshness_component),
        4,
    )


def profile_needs(profile: GuestProfile, config: GuestMemoryConfig) -> list[str]:
    if not profile.samples:
        return ["first_good_frontal_sample"]
    needs: list[str] = []
    best_by_pose: dict[str, float] = {}
    for sample in profile.samples:
        pose = sample.pose_bucket or "unknown"
        best_by_pose[pose] = max(best_by_pose.get(pose, 0.0), sample.usefulness)

    frontal_score = best_by_pose.get("frontal", 0.0)
    if frontal_score < config.stable_sample_usefulness:
        needs.append("better_frontal")

    useful_side = max(
        best_by_pose.get("left", 0.0),
        best_by_pose.get("right", 0.0),
        best_by_pose.get("left_34", 0.0),
        best_by_pose.get("right_34", 0.0),
    )
    if useful_side < config.min_sample_usefulness:
        needs.append("side_or_three_quarter")

    if len(profile.samples) < config.usable_min_samples:
        needs.append("more_consistent_samples")

    average_usefulness = float(np.mean([sample.usefulness for sample in profile.samples]))
    if average_usefulness < config.stable_sample_usefulness:
        needs.append("clearer_lighting_or_sharper_crop")

    centroid = profile.centroid
    if centroid is not None and len(profile.samples) >= 2:
        low_consistency = any(cosine_similarity(sample.embedding, centroid) < config.outlier_similarity for sample in profile.samples)
        if low_consistency:
            needs.append("cleaner_consistent_cluster")

    return needs


def _empty_match(status: str) -> MatchResult:
    return MatchResult(
        best_label=None,
        best_score=None,
        second_label=None,
        second_score=None,
        score_margin=None,
        accepted_label=None,
        is_known=False,
        status=status,
    )


def _state_for_profile(profile: GuestProfile, config: GuestMemoryConfig) -> str:
    if profile.strength >= config.stable_strength and len(profile.samples) >= config.usable_min_samples + 2:
        return "stable"
    if profile.strength >= config.usable_strength and len(profile.samples) >= config.usable_min_samples:
        return "usable"
    return "candidate"


def _profile_update_reason(profile: GuestProfile, prefix: str) -> str:
    if profile.needs:
        return f"{prefix}; needs {', '.join(profile.needs[:3])}"
    return f"{prefix}; profile complete enough for current thresholds"


def _matching_duplicate(profile: GuestProfile, sample: GuestSample, threshold: float) -> GuestSample | None:
    best: GuestSample | None = None
    best_score = -1.0
    for existing in profile.samples:
        score = cosine_similarity(sample.embedding, existing.embedding)
        if score >= threshold and score > best_score:
            best = existing
            best_score = score
    return best


def _should_replace_sample(existing: GuestSample, candidate: GuestSample) -> bool:
    if candidate.usefulness >= existing.usefulness + 0.03:
        return True
    if candidate.pose_bucket == existing.pose_bucket and candidate.quality_score >= existing.quality_score + 0.06:
        return True
    return False


def _select_profile_samples(samples: list[GuestSample], limit: int) -> list[GuestSample]:
    selected: list[GuestSample] = []
    for pose in ("frontal", "left_34", "left", "right_34", "right", "vertical", "down", None):
        pose_samples = [sample for sample in samples if sample.pose_bucket == pose]
        if not pose_samples:
            continue
        selected.append(max(pose_samples, key=lambda sample: sample.usefulness))
    for sample in sorted(samples, key=lambda item: item.usefulness, reverse=True):
        if not any(sample is existing for existing in selected):
            selected.append(sample)
        if len(selected) >= limit:
            break
    return selected[:limit]


def _consistency_component(profile: GuestProfile) -> float:
    centroid = profile.centroid
    if centroid is None or not profile.samples:
        return 0.0
    scores = [cosine_similarity(sample.embedding, centroid) for sample in profile.samples]
    return _clamp01((float(np.mean(scores)) - 0.70) / 0.25)


def _diversity_component(samples: list[GuestSample]) -> float:
    buckets = {sample.pose_bucket for sample in samples if sample.pose_bucket}
    if not buckets:
        return min(1.0, len(samples) / 3.0) * 0.5
    score = 0.45 if "frontal" in buckets else 0.25
    score += min(0.35, max(0, len(buckets) - 1) * 0.18)
    score += min(0.20, len(samples) / 10.0)
    return _clamp01(score)


def _pose_score(bucket: str | None) -> float:
    if bucket == "frontal":
        return 1.0
    if bucket in {"left_34", "right_34", "left", "right", "vertical", "down"}:
        return 0.72
    return 0.55


def _liveness_score(status: str, score: float | None) -> float:
    normalized = (score if score is not None else 0.80)
    if status in {"live", "real", "passed", "disabled"}:
        return _clamp01(normalized)
    if status == "uncertain":
        return 0.0
    return 0.0


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
