from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol

import numpy as np

from .config import GuestMemoryConfig
from .guest_memory import GuestProfile, GuestSample
from .identity import EnrollmentRecord, EnrollmentSample
from .utils import cosine_similarity, l2_normalize


POSE_BUCKETS = ("frontal", "left_34", "left", "right_34", "right", "vertical", "down")


class ProfileLike(Protocol):
    label: str
    embeddings: list[np.ndarray]


@dataclass(slots=True)
class SampleQualityRating:
    index: int
    score: float
    usefulness: float | None
    quality_score: float | None
    embedding_norm: float | None
    consistency: float
    duplicate_of: int | None
    is_outlier: bool
    pose_bucket: str | None = None
    liveness_status: str | None = None
    face_size: int | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ProfileQualityReport:
    label: str
    sample_count: int
    score_10: float
    status: str
    cohesion: float
    coverage: float
    count_score: float
    separation_score: float
    nearest_other_label: str | None
    nearest_other_similarity: float | None
    duplicate_groups: list[list[int]]
    outlier_indices: list[int]
    best_indices: list[int]
    curated_indices: list[int]
    needs: list[str]
    sample_ratings: list[SampleQualityRating]

    def to_payload(self) -> dict:
        return {
            "label": self.label,
            "sample_count": self.sample_count,
            "score_10": self.score_10,
            "status": self.status,
            "cohesion": self.cohesion,
            "coverage": self.coverage,
            "count_score": self.count_score,
            "separation_score": self.separation_score,
            "nearest_other_label": self.nearest_other_label,
            "nearest_other_similarity": self.nearest_other_similarity,
            "duplicate_groups": self.duplicate_groups,
            "outlier_indices": self.outlier_indices,
            "best_indices": self.best_indices,
            "curated_indices": self.curated_indices,
            "needs": self.needs,
            "sample_ratings": [
                {
                    "index": rating.index,
                    "score": rating.score,
                    "usefulness": rating.usefulness,
                    "quality_score": rating.quality_score,
                    "embedding_norm": rating.embedding_norm,
                    "consistency": rating.consistency,
                    "duplicate_of": rating.duplicate_of,
                    "is_outlier": rating.is_outlier,
                    "pose_bucket": rating.pose_bucket,
                    "liveness_status": rating.liveness_status,
                    "face_size": rating.face_size,
                    "reasons": rating.reasons,
                }
                for rating in self.sample_ratings
            ],
        }


@dataclass(slots=True)
class EmbeddingProfile:
    label: str
    embeddings: list[np.ndarray]


def rate_guest_profile(
    profile: GuestProfile,
    *,
    config: GuestMemoryConfig | None = None,
    comparison_profiles: Iterable[EmbeddingProfile] = (),
) -> ProfileQualityReport:
    return _rate_profile(
        label=profile.label,
        samples=list(profile.samples),
        embeddings=[sample.embedding for sample in profile.samples],
        config=config or GuestMemoryConfig(),
        comparison_profiles=comparison_profiles,
    )


def rate_enrollment_record(
    record: EnrollmentRecord,
    *,
    config: GuestMemoryConfig | None = None,
    comparison_profiles: Iterable[EmbeddingProfile] = (),
) -> ProfileQualityReport:
    captured_samples = [sample for sample in (record.samples or []) if not sample.is_template]
    metadata_is_known = bool(captured_samples)
    samples = (
        [_guest_sample_from_enrollment_sample(sample, index) for index, sample in enumerate(captured_samples)]
        if captured_samples
        else [
            GuestSample(
                embedding=np.asarray(embedding, dtype=np.float32),
                quality_score=0.0,
                usefulness=0.0,
                liveness_status="unknown",
                liveness_score=None,
                embedding_norm=None,
                pose_bucket=None,
                face_size=None,
                frame_index=index,
                timestamp_ms=0.0,
                source_track_id=-1,
            )
            for index, embedding in enumerate(record.embeddings)
        ]
    )
    return _rate_profile(
        label=record.label,
        samples=samples,
        embeddings=[sample.embedding for sample in samples],
        config=config or GuestMemoryConfig(),
        comparison_profiles=comparison_profiles,
        metadata_is_known=metadata_is_known,
    )


def embedding_profiles_from_guest_profiles(profiles: Iterable[GuestProfile]) -> list[EmbeddingProfile]:
    return [
        EmbeddingProfile(profile.label, [sample.embedding for sample in profile.samples])
        for profile in profiles
        if profile.samples
    ]


def embedding_profiles_from_enrollment_records(records: Iterable[EnrollmentRecord]) -> list[EmbeddingProfile]:
    return [
        EmbeddingProfile(record.label, [np.asarray(embedding, dtype=np.float32) for embedding in record.embeddings])
        for record in records
        if record.embeddings
    ]


def _guest_sample_from_enrollment_sample(sample: EnrollmentSample, index: int) -> GuestSample:
    return GuestSample(
        embedding=np.asarray(sample.embedding, dtype=np.float32),
        quality_score=0.0 if sample.quality_score is None else float(sample.quality_score),
        usefulness=(
            float(sample.usefulness)
            if sample.usefulness is not None
            else _enrollment_sample_usefulness(sample)
        ),
        liveness_status=sample.liveness_status or "unknown",
        liveness_score=sample.liveness_score,
        embedding_norm=sample.embedding_norm,
        pose_bucket=sample.pose_bucket or sample.bucket,
        face_size=sample.face_size,
        frame_index=index if sample.frame_index is None else int(sample.frame_index),
        timestamp_ms=0.0 if sample.timestamp_ms is None else float(sample.timestamp_ms),
        source_track_id=-1 if sample.source_track_id is None else int(sample.source_track_id),
    )


def _enrollment_sample_usefulness(sample: EnrollmentSample) -> float:
    quality = 0.0 if sample.quality_score is None else _clamp01(sample.quality_score)
    diversity = 0.0 if sample.diversity_score is None else _clamp01(sample.diversity_score)
    live = 0.75 if sample.liveness_status in {None, "unknown", "disabled"} else 1.0 if sample.liveness_status == "live" else 0.0
    return _clamp01((0.70 * quality) + (0.15 * diversity) + (0.15 * live))


def _rate_profile(
    *,
    label: str,
    samples: list[GuestSample],
    embeddings: list[np.ndarray],
    config: GuestMemoryConfig,
    comparison_profiles: Iterable[EmbeddingProfile],
    metadata_is_known: bool = True,
) -> ProfileQualityReport:
    if not embeddings:
        return ProfileQualityReport(
            label=label,
            sample_count=0,
            score_10=0.0,
            status="empty",
            cohesion=0.0,
            coverage=0.0,
            count_score=0.0,
            separation_score=0.0,
            nearest_other_label=None,
            nearest_other_similarity=None,
            duplicate_groups=[],
            outlier_indices=[],
            best_indices=[],
            curated_indices=[],
            needs=["first_good_frontal_sample"],
            sample_ratings=[],
        )

    vectors = [l2_normalize(np.asarray(embedding, dtype=np.float32)) for embedding in embeddings]
    centroid = l2_normalize(np.mean(np.stack(vectors), axis=0))
    consistencies = [cosine_similarity(vector, centroid) for vector in vectors]
    cohesion = _cohesion(vectors)
    duplicate_groups = _duplicate_groups(vectors, threshold=config.duplicate_similarity)
    duplicate_map = _duplicate_map(duplicate_groups)
    outlier_indices = [
        index for index, similarity in enumerate(consistencies)
        if len(vectors) >= 3 and similarity < config.outlier_similarity
    ]
    nearest_label, nearest_similarity = _nearest_other(vectors, comparison_profiles, own_label=label)
    separation_score = _separation_score(nearest_similarity, config)
    coverage = _coverage(samples) if metadata_is_known else 0.0
    count_score = min(1.0, len(vectors) / max(float(config.usable_min_samples + 3), 1.0))

    norm_scores = _norm_scores([sample.embedding_norm for sample in samples])
    ratings: list[SampleQualityRating] = []
    for index, sample in enumerate(samples):
        consistency_score = _clamp01((consistencies[index] - 0.70) / 0.25)
        usefulness = sample.usefulness if metadata_is_known else None
        quality = sample.quality_score if metadata_is_known else None
        sample_score = _sample_score(
            usefulness=usefulness,
            quality_score=quality,
            norm_score=norm_scores[index],
            consistency_score=consistency_score,
            duplicate_of=duplicate_map.get(index),
            is_outlier=index in outlier_indices,
        )
        reasons = _sample_reasons(
            sample=sample,
            metadata_is_known=metadata_is_known,
            consistency=consistencies[index],
            duplicate_of=duplicate_map.get(index),
            is_outlier=index in outlier_indices,
            config=config,
        )
        ratings.append(
            SampleQualityRating(
                index=index,
                score=round(sample_score, 4),
                usefulness=usefulness,
                quality_score=quality,
                embedding_norm=sample.embedding_norm,
                consistency=round(float(consistencies[index]), 4),
                duplicate_of=duplicate_map.get(index),
                is_outlier=index in outlier_indices,
                pose_bucket=sample.pose_bucket if metadata_is_known else None,
                liveness_status=sample.liveness_status if metadata_is_known else None,
                face_size=sample.face_size if metadata_is_known else None,
                reasons=reasons,
            )
        )

    mean_sample_score = float(np.mean([rating.score for rating in ratings]))
    profile_score = round(
        10.0
        * (
            0.34 * mean_sample_score
            + 0.22 * _clamp01((cohesion - 0.70) / 0.25)
            + 0.18 * coverage
            + 0.14 * separation_score
            + 0.12 * count_score
        ),
        2,
    )
    needs = _profile_needs(
        samples=samples,
        ratings=ratings,
        metadata_is_known=metadata_is_known,
        cohesion=cohesion,
        nearest_similarity=nearest_similarity,
        config=config,
    )
    best_indices = [rating.index for rating in sorted(ratings, key=lambda item: item.score, reverse=True)[:5]]
    curated_indices = _curated_indices(samples, ratings, config.max_samples_per_profile)
    return ProfileQualityReport(
        label=label,
        sample_count=len(vectors),
        score_10=profile_score,
        status=_status(profile_score, len(vectors), nearest_similarity, config),
        cohesion=round(float(cohesion), 4),
        coverage=round(float(coverage), 4),
        count_score=round(float(count_score), 4),
        separation_score=round(float(separation_score), 4),
        nearest_other_label=nearest_label,
        nearest_other_similarity=None if nearest_similarity is None else round(float(nearest_similarity), 4),
        duplicate_groups=duplicate_groups,
        outlier_indices=outlier_indices,
        best_indices=best_indices,
        curated_indices=curated_indices,
        needs=needs,
        sample_ratings=ratings,
    )


def _sample_score(
    *,
    usefulness: float | None,
    quality_score: float | None,
    norm_score: float,
    consistency_score: float,
    duplicate_of: int | None,
    is_outlier: bool,
) -> float:
    usefulness_score = 0.65 if usefulness is None else _clamp01(usefulness)
    visual_score = 0.55 if quality_score is None else _clamp01(quality_score)
    score = (
        0.42 * usefulness_score
        + 0.22 * visual_score
        + 0.18 * norm_score
        + 0.18 * consistency_score
    )
    if duplicate_of is not None:
        score -= 0.12
    if is_outlier:
        score -= 0.30
    return _clamp01(score)


def _cohesion(vectors: list[np.ndarray]) -> float:
    if len(vectors) < 2:
        return 1.0
    scores = []
    for i, left in enumerate(vectors):
        for right in vectors[i + 1:]:
            scores.append(cosine_similarity(left, right))
    return float(np.mean(scores)) if scores else 1.0


def _coverage(samples: list[GuestSample]) -> float:
    if not samples:
        return 0.0
    buckets = {sample.pose_bucket for sample in samples if sample.pose_bucket}
    score = 0.0
    if "frontal" in buckets:
        score += 0.32
    if "left_34" in buckets:
        score += 0.10
    if "right_34" in buckets:
        score += 0.10
    if "left" in buckets:
        score += 0.12
    if "right" in buckets:
        score += 0.12
    if "vertical" in buckets:
        score += 0.08
    if "down" in buckets:
        score += 0.08
    useful_count = sum(1 for sample in samples if sample.usefulness >= 0.72)
    score += min(0.12, useful_count * 0.03)
    return _clamp01(score)


def _duplicate_groups(vectors: list[np.ndarray], *, threshold: float) -> list[list[int]]:
    groups: list[list[int]] = []
    assigned: set[int] = set()
    for index, vector in enumerate(vectors):
        if index in assigned:
            continue
        group = [index]
        for other_index in range(index + 1, len(vectors)):
            if other_index in assigned:
                continue
            if cosine_similarity(vector, vectors[other_index]) >= threshold:
                group.append(other_index)
        if len(group) > 1:
            groups.append(group)
            assigned.update(group)
    return groups


def _duplicate_map(groups: list[list[int]]) -> dict[int, int]:
    result: dict[int, int] = {}
    for group in groups:
        keeper = group[0]
        for index in group[1:]:
            result[index] = keeper
    return result


def _nearest_other(
    vectors: list[np.ndarray],
    comparison_profiles: Iterable[EmbeddingProfile],
    *,
    own_label: str,
) -> tuple[str | None, float | None]:
    best_label: str | None = None
    best_score: float | None = None
    for profile in comparison_profiles:
        if profile.label == own_label:
            continue
        for probe in vectors:
            for candidate in profile.embeddings:
                if np.asarray(candidate).shape != probe.shape:
                    continue
                score = cosine_similarity(probe, candidate)
                if best_score is None or score > best_score:
                    best_label = profile.label
                    best_score = score
    return best_label, best_score


def _separation_score(nearest_similarity: float | None, config: GuestMemoryConfig) -> float:
    if nearest_similarity is None:
        return 1.0
    risk_floor = max(0.0, config.assign_threshold - 0.08)
    risk_ceiling = min(1.0, config.assign_threshold + 0.12)
    return _clamp01(1.0 - ((nearest_similarity - risk_floor) / max(risk_ceiling - risk_floor, 0.01)))


def _norm_scores(norms: list[float | None]) -> list[float]:
    known = [float(norm) for norm in norms if norm is not None]
    if not known:
        return [0.5 for _ in norms]
    low = min(known)
    high = max(known)
    if high - low < 1e-6:
        return [0.65 if norm is not None else 0.5 for norm in norms]
    return [0.5 if norm is None else _clamp01((float(norm) - low) / (high - low)) for norm in norms]


def _sample_reasons(
    *,
    sample: GuestSample,
    metadata_is_known: bool,
    consistency: float,
    duplicate_of: int | None,
    is_outlier: bool,
    config: GuestMemoryConfig,
) -> list[str]:
    reasons: list[str] = []
    if duplicate_of is not None:
        reasons.append(f"duplicate_of_{duplicate_of}")
    if is_outlier:
        reasons.append("embedding_outlier")
    if consistency < config.outlier_similarity:
        reasons.append("low_profile_consistency")
    if not metadata_is_known:
        reasons.append("metadata_missing")
        return reasons
    if sample.usefulness < config.min_sample_usefulness:
        reasons.append("low_usefulness")
    if sample.quality_score < config.stable_sample_usefulness:
        reasons.append("weak_crop_quality")
    if sample.pose_bucket is None:
        reasons.append("pose_unknown")
    return reasons


def _profile_needs(
    *,
    samples: list[GuestSample],
    ratings: list[SampleQualityRating],
    metadata_is_known: bool,
    cohesion: float,
    nearest_similarity: float | None,
    config: GuestMemoryConfig,
) -> list[str]:
    needs: list[str] = []
    if len(samples) < config.usable_min_samples:
        needs.append("more_consistent_samples")
    if cohesion < config.outlier_similarity:
        needs.append("cleaner_consistent_cluster")
    if nearest_similarity is not None and nearest_similarity >= max(config.assign_threshold, 0.54):
        needs.append("more_separation_from_nearest_identity")
    duplicate_count = sum(1 for rating in ratings if rating.duplicate_of is not None)
    if duplicate_count:
        needs.append("remove_duplicate_samples")
    if any(rating.is_outlier for rating in ratings):
        needs.append("remove_outliers")
    if not metadata_is_known:
        needs.append("capture_metadata_for_pose_lighting_goals")
        return needs
    best_by_pose: dict[str, float] = {}
    for sample in samples:
        if sample.pose_bucket is None:
            continue
        best_by_pose[sample.pose_bucket] = max(best_by_pose.get(sample.pose_bucket, 0.0), sample.usefulness)
    if best_by_pose.get("frontal", 0.0) < config.stable_sample_usefulness:
        needs.append("better_frontal")
    if max(
        best_by_pose.get("left", 0.0),
        best_by_pose.get("right", 0.0),
        best_by_pose.get("left_34", 0.0),
        best_by_pose.get("right_34", 0.0),
    ) < config.min_sample_usefulness:
        needs.append("side_or_three_quarter")
    if float(np.mean([sample.usefulness for sample in samples])) < config.stable_sample_usefulness:
        needs.append("clearer_lighting_or_sharper_crop")
    return needs


def _curated_indices(samples: list[GuestSample], ratings: list[SampleQualityRating], limit: int) -> list[int]:
    selected: list[int] = []
    by_index = {rating.index: rating for rating in ratings}
    for pose in POSE_BUCKETS:
        pose_ratings = [rating for rating in ratings if samples[rating.index].pose_bucket == pose and not rating.is_outlier]
        if pose_ratings:
            selected.append(max(pose_ratings, key=lambda rating: rating.score).index)
    for rating in sorted(ratings, key=lambda item: item.score, reverse=True):
        if rating.is_outlier or rating.duplicate_of is not None:
            continue
        if rating.index not in selected:
            selected.append(rating.index)
        if len(selected) >= limit:
            break
    if not selected and ratings:
        selected.append(max(ratings, key=lambda rating: rating.score).index)
    return sorted(selected[:limit], key=lambda index: by_index[index].score, reverse=True)


def _status(score_10: float, sample_count: int, nearest_similarity: float | None, config: GuestMemoryConfig) -> str:
    if sample_count == 0:
        return "empty"
    if nearest_similarity is not None and nearest_similarity >= max(config.assign_threshold, 0.54):
        return "confusion_risk"
    if sample_count < config.usable_min_samples:
        return "candidate"
    if score_10 >= 8.0:
        return "strong"
    if score_10 >= 6.0:
        return "usable_but_incomplete"
    return "weak"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
