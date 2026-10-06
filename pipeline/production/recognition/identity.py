from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np

from pipeline.production.recognition.backend_ids import INSIGHTFACE_BACKEND_ID
from pipeline.production.types import MatchResult
from pipeline.production.utils import json_ready_float_list


EMBEDDING_ENROLLMENT_PIPELINE_VERSION = "enrollment-source-backed-v1"
EMBEDDING_ALIGNMENT_VERSION = "arcface-112-v1-padding-0"
IDENTITY_ROLES = frozenset({"student", "teacher", "staff", "admin", "cleaner"})
IDENTITY_ROLE_ORDER = ("student", "teacher", "staff", "admin", "cleaner")


def normalize_identity_role(value: object) -> str | None:
    if value is None or not str(value).strip():
        return None
    role = str(value).strip().lower()
    if role not in IDENTITY_ROLES:
        raise ValueError(f"Identity role must be one of: {', '.join(sorted(IDENTITY_ROLES))}")
    return role


def normalize_identity_roles(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    raw_values = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple, set, frozenset)) else [value]
    normalized = {role for item in raw_values if (role := normalize_identity_role(item)) is not None}
    return tuple(role for role in IDENTITY_ROLE_ORDER if role in normalized)


@lru_cache(maxsize=16)
def _file_sha256(path: str, _modified_ns: int, _size_bytes: int) -> str | None:
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_embedding_model_manifest(
    *,
    backend_namespace: str,
    model_path: str | Path | None,
    embedding_dimension: int,
    source_media_manifest_hash: str | None = None,
) -> dict[str, Any]:
    """Describe the exact derived-vector contract without storing source pixels."""
    checkpoint_name = None if model_path is None else Path(model_path).name
    is_rgb_namespace = backend_namespace.endswith("-rgb-v1")
    manifest: dict[str, Any] = {
        "backendNamespace": backend_namespace,
        "inputColorSpace": "RGB" if is_rgb_namespace else "BGR",
        "preprocessingVersion": "cvlface-adaface-rgb-v1" if is_rgb_namespace else "legacy-adaface-bgr-v0",
        "alignmentVersion": EMBEDDING_ALIGNMENT_VERSION,
        "embeddingDimension": int(embedding_dimension),
        "enrollmentPipelineVersion": EMBEDDING_ENROLLMENT_PIPELINE_VERSION,
    }
    if checkpoint_name:
        manifest["checkpointName"] = checkpoint_name
    checkpoint_sha256 = None
    if model_path is not None:
        checkpoint = Path(model_path).resolve()
        if checkpoint.is_file():
            stat = checkpoint.stat()
            checkpoint_sha256 = _file_sha256(str(checkpoint), stat.st_mtime_ns, stat.st_size)
    if checkpoint_sha256:
        manifest["checkpointSha256"] = checkpoint_sha256
    if source_media_manifest_hash:
        manifest["sourceMediaManifestHash"] = source_media_manifest_hash
    return manifest


def _atomic_json_write(target: Path, payload: dict) -> None:
    """Replace a JSON document without exposing a partial registry to readers."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(
        target.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(slots=True)
class EnrollmentSample:
    embedding: np.ndarray
    quality_score: float | None = None
    usefulness: float | None = None
    embedding_norm: float | None = None
    pose_bucket: str | None = None
    face_size: int | None = None
    frame_index: int | None = None
    timestamp_ms: float | None = None
    source_track_id: int | None = None
    bucket: str | None = None
    face_confidence: float | None = None
    blur_score: float | None = None
    brightness_score: float | None = None
    diversity_score: float | None = None
    is_template: bool = False
    source_session_id: str | None = None
    source_object_key: str | None = None
    source_sha256: str | None = None
    source_media_manifest_hash: str | None = None


def source_media_manifest_hash_for_samples(samples: list[EnrollmentSample] | None) -> str | None:
    """Return one deterministic source-manifest reference for a derived identity."""
    if not samples:
        return None
    hashes = sorted({
        sample.source_media_manifest_hash
        for sample in samples
        if sample.source_media_manifest_hash
    })
    if not hashes:
        return None
    if len(hashes) == 1:
        return hashes[0]
    digest = hashlib.sha256()
    digest.update("\n".join(hashes).encode("ascii"))
    return digest.hexdigest()


@dataclass(slots=True)
class EnrollmentRecord:
    label: str
    embeddings: list[np.ndarray]
    samples: list[EnrollmentSample] | None = None
    enabled: bool = True
    role: str | None = None
    roles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized = normalize_identity_roles(self.roles or self.role)
        self.roles = normalized
        self.role = normalized[0] if normalized else None


@dataclass(frozen=True, slots=True)
class EnrollmentSnapshot:
    """Immutable matcher generation swapped after a registry mutation."""

    revision: int
    embedding_backend: str | None
    identities: tuple[tuple[str, tuple[np.ndarray, ...]], ...]
    template_matrix: np.ndarray
    template_identity_indices: np.ndarray

    def match(
        self,
        embedding: np.ndarray,
        threshold: float,
        embedding_backend: str,
    ) -> MatchResult:
        if self.embedding_backend not in {None, embedding_backend}:
            return _empty_match("incompatible_backend")
        if not self.identities or not len(self.template_matrix):
            return _empty_match("no_enrollment")
        query = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query))
        if norm > 0.0:
            query = query / norm
        similarities = self.template_matrix @ query
        best_by_identity = np.full(len(self.identities), -np.inf, dtype=np.float32)
        np.maximum.at(best_by_identity, self.template_identity_indices, similarities)
        label_scores = {
            label: float(score)
            for (label, _candidates), score in zip(self.identities, best_by_identity, strict=True)
            if np.isfinite(score)
        }
        return _ranked_match(label_scores, threshold)


class EnrollmentStore:
    def __init__(
        self,
        records: list[EnrollmentRecord] | None = None,
        embedding_backend: str | None = None,
        model_manifest: dict[str, Any] | None = None,
    ) -> None:
        self.records = records or []
        self.embedding_backend = embedding_backend
        self.model_manifest = None if model_manifest is None else dict(model_manifest)
        self._lock = threading.RLock()
        self._revision = 0

    @property
    def revision(self) -> int:
        """Monotonic in-process generation used to invalidate live match evidence."""
        with self._lock:
            return self._revision

    def labels(self) -> list[str]:
        with self._lock:
            return [record.label for record in self.records]

    def identity_count(self) -> int:
        with self._lock:
            return len(self.records)

    def enabled_identity_count(self) -> int:
        with self._lock:
            return sum(1 for record in self.records if record.enabled)

    def snapshot(self) -> EnrollmentSnapshot:
        with self._lock:
            identities: list[tuple[str, tuple[np.ndarray, ...]]] = []
            template_rows: list[np.ndarray] = []
            template_identity_indices: list[int] = []
            for record in self.records:
                if not record.enabled:
                    continue
                identity_index = len(identities)
                active_embeddings = record.embeddings
                if record.samples is not None and len(record.samples) == len(record.embeddings):
                    derived_templates = [
                        embedding
                        for embedding, sample in zip(record.embeddings, record.samples, strict=True)
                        if sample.is_template
                    ]
                    # Legacy enrollments contain one global centroid alongside
                    # their raw samples. Preserve their established matcher
                    # behavior. New pose-cluster enrollments contain multiple
                    # derived templates and intentionally match only those,
                    # while retaining raw source-backed samples for audit and
                    # future rebuilds.
                    if len(derived_templates) >= 2:
                        active_embeddings = derived_templates
                embeddings: list[np.ndarray] = []
                for embedding in active_embeddings:
                    frozen = np.asarray(embedding, dtype=np.float32).copy()
                    frozen.setflags(write=False)
                    embeddings.append(frozen)
                    norm = float(np.linalg.norm(frozen))
                    template_rows.append(frozen if norm == 0.0 else frozen / norm)
                    template_identity_indices.append(identity_index)
                identities.append((record.label, tuple(embeddings)))
            template_matrix = np.ascontiguousarray(
                template_rows,
                dtype=np.float32,
            )
            if not template_rows:
                template_matrix = np.empty((0, 0), dtype=np.float32)
            template_matrix.setflags(write=False)
            identity_indices = np.asarray(template_identity_indices, dtype=np.intp)
            identity_indices.setflags(write=False)
            return EnrollmentSnapshot(
                revision=self._revision,
                embedding_backend=self.embedding_backend,
                identities=tuple(identities),
                template_matrix=template_matrix,
                template_identity_indices=identity_indices,
            )

    def _mark_changed_locked(self) -> None:
        self._revision += 1

    @classmethod
    def load(cls, path: str | Path | None) -> "EnrollmentStore":
        if path is None:
            return cls([])

        source = Path(path)
        if not source.exists():
            return cls([])

        payload = json.loads(source.read_text(encoding="utf-8"))
        records = [
            EnrollmentRecord(
                label=item["label"],
                embeddings=[np.asarray(embedding, dtype=np.float32) for embedding in item["embeddings"]],
                samples=_load_samples(item.get("samples")),
                enabled=bool(item.get("enabled", True)),
                roles=normalize_identity_roles(item.get("roles", item.get("role"))),
            )
            for item in payload.get("identities", [])
        ]
        embedding_backend = payload.get("embedding_backend")
        if embedding_backend is None and records:
            # Older files were generated by the original InsightFace-only flow.
            embedding_backend = INSIGHTFACE_BACKEND_ID
        return cls(
            records,
            embedding_backend=embedding_backend,
            model_manifest=payload.get("model_manifest"),
        )

    @classmethod
    def from_payload(cls, payload: dict) -> "EnrollmentStore":
        records = [
            EnrollmentRecord(
                label=item["label"],
                embeddings=[np.asarray(embedding, dtype=np.float32) for embedding in item["embeddings"]],
                samples=_load_samples(item.get("samples")),
                enabled=bool(item.get("enabled", True)),
                roles=normalize_identity_roles(item.get("roles", item.get("role"))),
            )
            for item in payload.get("identities", [])
        ]
        embedding_backend = payload.get("embedding_backend")
        if embedding_backend is None and records:
            embedding_backend = INSIGHTFACE_BACKEND_ID
        return cls(
            records,
            embedding_backend=embedding_backend,
            model_manifest=payload.get("model_manifest"),
        )

    def save(self, path: str | Path) -> None:
        with self._lock:
            payload = self.to_payload()
        _atomic_json_write(Path(path), payload)

    def to_payload(self) -> dict:
        with self._lock:
            return {
                "embedding_backend": self.embedding_backend,
                **({"model_manifest": dict(self.model_manifest)} if self.model_manifest else {}),
                "identities": [
                    {
                        "label": record.label,
                        "enabled": record.enabled,
                        **({"role": record.role} if record.role else {}),
                        **({"roles": list(record.roles)} if record.roles else {}),
                        "embeddings": [json_ready_float_list(embedding) for embedding in record.embeddings],
                        **({"samples": [_sample_to_payload(sample) for sample in record.samples]} if record.samples else {}),
                    }
                    for record in self.records
                ]
            }

    def add(self, label: str, embeddings: list[np.ndarray], embedding_backend: str) -> None:
        with self._lock:
            self._ensure_backend_locked(embedding_backend)
            self.records.append(EnrollmentRecord(label=label, embeddings=embeddings))
            self._mark_changed_locked()

    def upsert_embeddings(
        self,
        label: str,
        embeddings: list[np.ndarray],
        embedding_backend: str
    ) -> EnrollmentRecord:
        with self._lock:
            self._ensure_backend_locked(embedding_backend)
            record = self._find_record(label)
            if record is None:
                record = EnrollmentRecord(label=label, embeddings=[])
                self.records.append(record)
            copied_embeddings = [np.asarray(embedding, dtype=np.float32) for embedding in embeddings]
            record.embeddings.extend(copied_embeddings)
            if record.samples is not None:
                record.samples.extend(EnrollmentSample(embedding=embedding) for embedding in copied_embeddings)
            self._mark_changed_locked()
            return record

    def upsert_samples(
        self,
        label: str,
        samples: list[EnrollmentSample],
        embedding_backend: str
    ) -> EnrollmentRecord:
        with self._lock:
            self._ensure_backend_locked(embedding_backend)
            record = self._find_record(label)
            if record is None:
                record = EnrollmentRecord(label=label, embeddings=[], samples=[])
                self.records.append(record)
            record.embeddings.extend(np.asarray(sample.embedding, dtype=np.float32) for sample in samples)
            if record.samples is None:
                record.samples = []
            record.samples.extend(_copy_sample(sample) for sample in samples)
            self._mark_changed_locked()
            return record

    def replace_samples(
        self,
        label: str,
        samples: list[EnrollmentSample],
        embedding_backend: str,
    ) -> EnrollmentRecord:
        """Replace one full enrollment without carrying forward old vectors."""
        with self._lock:
            self._ensure_backend_locked(embedding_backend)
            copied_samples = [_copy_sample(sample) for sample in samples]
            existing = self._find_record(label)
            replacement = EnrollmentRecord(
                label=label,
                embeddings=[np.asarray(sample.embedding, dtype=np.float32) for sample in copied_samples],
                samples=copied_samples,
                enabled=True if existing is None else existing.enabled,
                role=None if existing is None else existing.role,
                roles=() if existing is None else existing.roles,
            )
            index = self._find_index(label)
            if index is None:
                self.records.append(replacement)
            else:
                self.records[index] = replacement
            self._mark_changed_locked()
            return replacement

    def rename(self, old_label: str, new_label: str) -> bool:
        with self._lock:
            old_label = old_label.strip()
            new_label = new_label.strip()
            if not new_label:
                raise ValueError("Enrollment label cannot be empty")
            record = self._find_record(old_label)
            if record is None:
                return False
            existing = self._find_record(new_label)
            if existing is not None and existing is not record:
                raise ValueError(f"Identity '{new_label}' already exists")
            if record.label == new_label:
                return True
            record.label = new_label
            self._mark_changed_locked()
            return True

    def delete(self, label: str) -> bool:
        with self._lock:
            index = self._find_index(label)
            if index is None:
                return False
            del self.records[index]
            self._mark_changed_locked()
            return True

    def set_enabled(self, label: str, enabled: bool) -> bool:
        """Enable or suspend one identity; return False only when the label is missing."""
        with self._lock:
            record = self._find_record(label)
            if record is None:
                return False
            value = bool(enabled)
            if record.enabled != value:
                record.enabled = value
                self._mark_changed_locked()
            return True

    def set_role(self, label: str, role: object) -> bool:
        """Legacy single-role setter. Replaces the role set with one role."""
        return self.set_roles(label, [role])

    def set_roles(self, label: str, roles: object) -> bool:
        """Assign validated membership/access roles; return False only when missing."""
        with self._lock:
            record = self._find_record(label)
            if record is None:
                return False
            values = normalize_identity_roles(roles)
            if record.roles != values:
                record.roles = values
                record.role = values[0] if values else None
                self._mark_changed_locked()
            return True

    def clear(self) -> None:
        with self._lock:
            changed = bool(self.records) or self.embedding_backend is not None
            self.records.clear()
            self.embedding_backend = None
            self.model_manifest = None
            if changed:
                self._mark_changed_locked()

    def replace_from(self, source: "EnrollmentStore") -> None:
        """Replace contents without invalidating references held by live pipelines."""
        if source is self:
            return
        with source._lock:
            embedding_backend = source.embedding_backend
            model_manifest = None if source.model_manifest is None else dict(source.model_manifest)
            records = [_copy_record(record) for record in source.records]
        with self._lock:
            self.embedding_backend = embedding_backend
            self.model_manifest = model_manifest
            self.records = records
            self._mark_changed_locked()

    def source_media_manifest_hash(self) -> str | None:
        with self._lock:
            samples = [
                sample
                for record in self.records
                if record.samples
                for sample in record.samples
            ]
        return source_media_manifest_hash_for_samples(samples)

    def summaries(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "label": record.label,
                    "embedding_count": len(record.embeddings)
                }
                for record in self.records
            ]

    def identity_states(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "label": record.label,
                    "enabled": record.enabled,
                    **({"role": record.role} if record.role else {}),
                    **({"roles": list(record.roles)} if record.roles else {}),
                    "embedding_count": len(record.embeddings),
                }
                for record in self.records
            ]

    def has_label(self, label: str) -> bool:
        with self._lock:
            return self._find_record(label) is not None

    def match(self, embedding: np.ndarray, threshold: float, embedding_backend: str) -> MatchResult:
        return self.snapshot().match(embedding, threshold, embedding_backend)

    def ensure_backend(self, embedding_backend: str) -> None:
        with self._lock:
            self._ensure_backend_locked(embedding_backend)

    def _find_record(self, label: str) -> EnrollmentRecord | None:
        for record in self.records:
            if record.label == label:
                return record
        return None

    def _find_index(self, label: str) -> int | None:
        for index, record in enumerate(self.records):
            if record.label == label:
                return index
        return None

    def _ensure_backend_locked(self, embedding_backend: str) -> None:
        if self.embedding_backend is None:
            self.embedding_backend = embedding_backend
            return
        if self.embedding_backend != embedding_backend:
            raise ValueError(
                f"Enrollment embeddings use backend '{self.embedding_backend}', not '{embedding_backend}'"
            )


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


def _ranked_match(label_scores: dict[str, float], threshold: float) -> MatchResult:
    ranked = sorted(label_scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return _empty_match("no_enrollment")
    best_label, best_score = ranked[0]
    second_label, second_score = (ranked[1] if len(ranked) > 1 else (None, None))
    margin = None if second_score is None else best_score - second_score
    accepted = best_score >= threshold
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


class EnrollmentRegistry:
    def __init__(self, stores: dict[str, EnrollmentStore] | None = None) -> None:
        self.stores = stores or {}

    @classmethod
    def load(cls, path: str | Path, legacy_path: str | Path | None = None) -> "EnrollmentRegistry":
        source = Path(path)
        if source.exists():
            payload = json.loads(source.read_text(encoding="utf-8"))
            stores = {
                store_payload["embedding_backend"]: EnrollmentStore.from_payload(store_payload)
                for store_payload in payload.get("stores", [])
                if store_payload.get("embedding_backend")
            }
            return cls(stores)

        if legacy_path is not None:
            legacy_store = EnrollmentStore.load(legacy_path)
            if legacy_store.embedding_backend is not None:
                return cls({legacy_store.embedding_backend: legacy_store})

        return cls({})

    def save(self, path: str | Path) -> None:
        payload = self._payload()
        _atomic_json_write(Path(path), payload)

    def save_with_store(self, path: str | Path, store: EnrollmentStore) -> None:
        """Persist a staged store before making it visible to live matching."""
        backend = store.embedding_backend
        if backend is None:
            raise ValueError("Enrollment store must declare an embedding backend")
        _atomic_json_write(Path(path), self._payload({backend: store}))

    def _payload(
        self,
        replacements: dict[str, EnrollmentStore] | None = None,
    ) -> dict:
        stores = dict(self.stores)
        stores.update(replacements or {})
        return {
            "stores": [
                stores[backend].to_payload()
                for backend in sorted(stores)
                if stores[backend].embedding_backend is not None
            ]
        }

    def get_store(self, embedding_backend: str) -> EnrollmentStore:
        if embedding_backend not in self.stores:
            self.stores[embedding_backend] = EnrollmentStore([], embedding_backend=embedding_backend)
        return self.stores[embedding_backend]

    def replace_store(self, store: EnrollmentStore, fallback_backend: str | None = None) -> EnrollmentStore:
        backend = store.embedding_backend or fallback_backend
        if backend is None:
            raise ValueError("Enrollment store must declare an embedding backend")
        store.ensure_backend(backend)
        current = self.stores.get(backend)
        if current is None:
            self.stores[backend] = store
            return store
        current.replace_from(store)
        return current

def _load_samples(payload: object) -> list[EnrollmentSample] | None:
    if not isinstance(payload, list):
        return None
    samples: list[EnrollmentSample] = []
    for item in payload:
        if not isinstance(item, dict) or "embedding" not in item:
            continue
        samples.append(
            EnrollmentSample(
                embedding=np.asarray(item["embedding"], dtype=np.float32),
                quality_score=_optional_float(item.get("quality_score")),
                usefulness=_optional_float(item.get("usefulness")),
                embedding_norm=_optional_float(item.get("embedding_norm")),
                pose_bucket=None if item.get("pose_bucket") is None else str(item.get("pose_bucket")),
                face_size=None if item.get("face_size") is None else int(item.get("face_size")),
                frame_index=None if item.get("frame_index") is None else int(item.get("frame_index")),
                timestamp_ms=_optional_float(item.get("timestamp_ms")),
                source_track_id=None if item.get("source_track_id") is None else int(item.get("source_track_id")),
                bucket=None if item.get("bucket") is None else str(item.get("bucket")),
                face_confidence=_optional_float(item.get("face_confidence")),
                blur_score=_optional_float(item.get("blur_score")),
                brightness_score=_optional_float(item.get("brightness_score")),
                diversity_score=_optional_float(item.get("diversity_score")),
                is_template=bool(item.get("is_template", False)),
                source_session_id=None if item.get("source_session_id") is None else str(item.get("source_session_id")),
                source_object_key=None if item.get("source_object_key") is None else str(item.get("source_object_key")),
                source_sha256=None if item.get("source_sha256") is None else str(item.get("source_sha256")),
                source_media_manifest_hash=(
                    None
                    if item.get("source_media_manifest_hash") is None
                    else str(item.get("source_media_manifest_hash"))
                ),
            )
        )
    return samples


def _sample_to_payload(sample: EnrollmentSample) -> dict:
    return {
        "embedding": json_ready_float_list(sample.embedding),
        "quality_score": sample.quality_score,
        "usefulness": sample.usefulness,
        "embedding_norm": sample.embedding_norm,
        "pose_bucket": sample.pose_bucket,
        "face_size": sample.face_size,
        "frame_index": sample.frame_index,
        "timestamp_ms": sample.timestamp_ms,
        "source_track_id": sample.source_track_id,
        "bucket": sample.bucket,
        "face_confidence": sample.face_confidence,
        "blur_score": sample.blur_score,
        "brightness_score": sample.brightness_score,
        "diversity_score": sample.diversity_score,
        "is_template": sample.is_template,
        "source_session_id": sample.source_session_id,
        "source_object_key": sample.source_object_key,
        "source_sha256": sample.source_sha256,
        "source_media_manifest_hash": sample.source_media_manifest_hash,
    }


def _copy_sample(sample: EnrollmentSample) -> EnrollmentSample:
    return EnrollmentSample(
        embedding=np.array(sample.embedding, dtype=np.float32, copy=True),
        quality_score=sample.quality_score,
        usefulness=sample.usefulness,
        embedding_norm=sample.embedding_norm,
        pose_bucket=sample.pose_bucket,
        face_size=sample.face_size,
        frame_index=sample.frame_index,
        timestamp_ms=sample.timestamp_ms,
        source_track_id=sample.source_track_id,
        bucket=sample.bucket,
        face_confidence=sample.face_confidence,
        blur_score=sample.blur_score,
        brightness_score=sample.brightness_score,
        diversity_score=sample.diversity_score,
        is_template=sample.is_template,
        source_session_id=sample.source_session_id,
        source_object_key=sample.source_object_key,
        source_sha256=sample.source_sha256,
        source_media_manifest_hash=sample.source_media_manifest_hash,
    )


def _copy_record(record: EnrollmentRecord) -> EnrollmentRecord:
    return EnrollmentRecord(
        label=record.label,
        embeddings=[np.array(embedding, dtype=np.float32, copy=True) for embedding in record.embeddings],
        samples=None if record.samples is None else [_copy_sample(sample) for sample in record.samples],
        enabled=record.enabled,
        role=record.role,
        roles=record.roles,
    )


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)
