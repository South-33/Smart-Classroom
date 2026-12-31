from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.cookiejar import DefaultCookiePolicy
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
try:
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
except ImportError:  # pragma: no cover - fallback when requests is absent
    _requests = None
    _HTTPAdapter = None

from pipeline.runtime.config import load_config
from pipeline.recognition.candidate_gallery import (
    candidate_profile_export,
    delete_candidate_profile,
    record_source_confirmations,
)
from pipeline.recognition.enrollment_pose_targets import pitch_matches_vertical_target
from pipeline.recognition.enrollment_video import (
    enroll_from_frame_files,
    video_enrollment_result_payload,
)
from pipeline.recognition.identity import (
    EnrollmentSample,
    build_embedding_model_manifest,
    normalize_identity_role,
    normalize_identity_roles,
    source_media_manifest_hash_for_samples,
)
from pipeline.runtime.jetson_performance import is_jetson
from pipeline.recognition.profile_images import save_profile_image

ROOT_DIR = Path(__file__).resolve().parents[2]
EnrollmentRuntime = Any
logger = logging.getLogger(__name__)

_SAMPLE_METADATA_FIELDS = (
    ("qualityScore", "quality_score"),
    ("faceConfidence", "face_confidence"),
    ("faceSize", "face_size"),
    ("blurScore", "blur_score"),
    ("brightnessScore", "brightness_score"),
    ("bucket", "bucket"),
    ("sourceFrameIndex", "frame_index"),
    ("sourceTimestampMs", "timestamp_ms"),
    ("sourceTrackId", "source_track_id"),
)


def _create_http_session(pool_size: int = 8):
    if _requests is None or _HTTPAdapter is None:
        return None
    session = _requests.Session()
    session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
    adapter = _HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_UPLOAD_HTTP_SESSION = _create_http_session(pool_size=8)


class ConvexHttpClient:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self._session = _create_http_session(pool_size=8)

    def query(self, path: str, args: dict[str, Any]) -> Any:
        return self._call("query", path, args)

    def mutation(self, path: str, args: dict[str, Any]) -> Any:
        return self._call("mutation", path, args)

    def action(self, path: str, args: dict[str, Any]) -> Any:
        return self._call("action", path, args)

    def _call(self, function_type: str, path: str, args: dict[str, Any]) -> Any:
        body = json.dumps({"path": path, "args": args, "format": "json"}).encode("utf-8")
        url = f"{self.url}/api/{function_type}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._session is not None:
            try:
                response = self._session.post(url, data=body, headers=headers, timeout=30)
            except _requests.RequestException as exc:
                raise HostedEnrollmentTransportError(
                    f"Convex {function_type} {path} failed: {exc}"
                ) from exc
            if response.status_code >= 400:
                message = f"Convex {function_type} {path} failed: HTTP {response.status_code}"
                if response.status_code in {408, 429} or response.status_code >= 500:
                    raise HostedEnrollmentTransportError(message)
                raise RuntimeError(message)
            payload = response.json()
        else:
            request = Request(url, data=body, headers=headers, method="POST")
            try:
                with urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                message = f"Convex {function_type} {path} failed: {exc}"
                if exc.code in {408, 429} or exc.code >= 500:
                    raise HostedEnrollmentTransportError(message) from exc
                raise RuntimeError(message) from exc
            except (URLError, TimeoutError) as exc:
                raise HostedEnrollmentTransportError(
                    f"Convex {function_type} {path} failed: {exc}"
                ) from exc
        if payload.get("status") != "success":
            # ConvexError (user-facing) propagates in errorData; generic server errors use errorMessage.
            error_msg = (
                payload.get("errorData")
                or payload.get("errorMessage")
                or f"Convex {function_type} {path} failed"
            )
            raise RuntimeError(str(error_msg))
        return payload.get("value")


def default_enrollment_config(runtime: EnrollmentRuntime):
    active_config = getattr(runtime, "config", None)
    if active_config is not None:
        return active_config
    config_path = getattr(runtime, "config_path", None)
    if config_path is None or not config_path.exists():
        raise RuntimeError("Enrollment requires the active production configuration")
    return load_config(config_path)


def worker_args(token: str | None) -> dict[str, str]:
    if not token:
        raise RuntimeError("MODEL_WORKER_TOKEN is required for Convex worker calls")
    return {"workerToken": token}


_MAX_SYNC_EMBEDDINGS = 64
_MAX_ENROLLMENT_FRAME_BYTES = 16 * 1024 * 1024
_MAX_RETRY_BACKOFF_SECONDS = 60.0
_MAX_PARALLEL_FRAME_DOWNLOADS = 3
_PROCESSING_FRAME_VARIANT = "jpeg-max720-v1"


class HostedEnrollmentTransportError(RuntimeError):
    """A network/storage failure that can be retried without new capture data."""


class HostedEnrollmentAlreadyClaimed(RuntimeError):
    """Another worker atomically claimed the uploaded session first."""


_SUBPROCESS_SUBSCRIBE_SCRIPT = """
import json, sys
try:
    from convex import ConvexClient
    spec = json.loads(sys.stdin.read())
    client = ConvexClient(spec["url"])
    for value in client.subscribe(spec["path"], spec["args"]):
        sys.stdout.write(json.dumps({"value": value}, separators=(",", ":")) + "\\n")
        sys.stdout.flush()
except Exception as exc:
    sys.stdout.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\\n")
    sys.stdout.flush()
    sys.exit(1)
""".strip()


class _SubprocessQuerySubscription:
    """Runs convex-py's GIL-blocking Rust WebSocket subscription in a child process."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self._proc = proc
        self._closed = False
        self._lock = threading.Lock()

    def __aiter__(self) -> _SubprocessQuerySubscription:
        return self

    async def _close(self) -> None:
        await asyncio.to_thread(self.unsubscribe)

    async def __anext__(self) -> Any:
        line = await asyncio.to_thread(self._readline)
        if not line:
            if self._closed:
                raise StopAsyncIteration
            code = self._proc.poll()
            if code is None:
                try:
                    code = await asyncio.to_thread(self._proc.wait, 0.5)
                except subprocess.TimeoutExpired:
                    code = self._proc.poll()
            await self._close()
            if code not in (None, 0):
                raise HostedEnrollmentTransportError(
                    f"Convex subscription subprocess exited with code {code}"
                )
            raise StopAsyncIteration
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            await self._close()
            raise HostedEnrollmentTransportError(
                f"Malformed Convex subscription payload: {line[:120]!r}"
            ) from exc
        if not isinstance(payload, dict):
            await self._close()
            raise HostedEnrollmentTransportError("Unexpected Convex subscription payload type")
        if "error" in payload:
            await self._close()
            raise HostedEnrollmentTransportError(str(payload["error"]))
        if "value" not in payload:
            await self._close()
            raise HostedEnrollmentTransportError("Convex subscription payload missing 'value'")
        return payload["value"]

    def _readline(self) -> str:
        stdout = self._proc.stdout
        if stdout is None or self._closed:
            return ""
        try:
            return stdout.readline()
        except (OSError, ValueError):
            return ""

    def unsubscribe(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass


class _SubprocessConvexClient:
    def __init__(self, url: str, *, script: str = _SUBPROCESS_SUBSCRIBE_SCRIPT) -> None:
        self._url = str(url)
        self._script = script

    def subscribe(self, path: str, args: dict[str, Any]) -> _SubprocessQuerySubscription:
        popen_kwargs: dict[str, Any] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", self._script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            **popen_kwargs,
        )
        sub = _SubprocessQuerySubscription(proc)
        if proc.stdin is None:
            sub.unsubscribe()
            raise HostedEnrollmentTransportError("Convex subscription subprocess stdin unavailable")
        try:
            proc.stdin.write(json.dumps({"url": self._url, "path": path, "args": args}))
            proc.stdin.close()
        except OSError as exc:
            try:
                proc.stdin.close()
            except Exception:
                pass
            sub.unsubscribe()
            raise HostedEnrollmentTransportError(
                f"Failed to start Convex subscription subprocess: {exc}"
            ) from exc
        return sub


def _create_reactive_convex_client(url: str):
    if importlib.util.find_spec("convex") is None:
        raise RuntimeError(
            "Reactive Convex enrollment requires the pinned 'convex' Python package"
        )
    return _SubprocessConvexClient(url)


def _embedding_key(embedding: object) -> str:
    values = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if values.size == 0 or values.size > 2048 or not np.all(np.isfinite(values)):
        raise ValueError("Identity sync received an invalid embedding")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _upload_signed_bytes(url: str, payload: bytes, content_type: str) -> None:
    headers = {
        "Content-Type": str(content_type),
        "Content-Length": str(len(payload)),
    }
    if _UPLOAD_HTTP_SESSION is not None:
        try:
            response = _UPLOAD_HTTP_SESSION.put(
                str(url),
                data=payload,
                headers=headers,
                timeout=30,
            )
            status = int(response.status_code)
        except _requests.RequestException as exc:
            raise HostedEnrollmentTransportError(
                f"Unable to upload reviewed candidate source media: {exc}"
            ) from exc
    else:
        request = Request(str(url), data=payload, headers=headers, method="PUT")
        try:
            with urlopen(request, timeout=30) as response:
                status = int(getattr(response, "status", 200))
        except (HTTPError, URLError, TimeoutError) as exc:
            raise HostedEnrollmentTransportError(
                f"Unable to upload reviewed candidate source media: {exc}"
            ) from exc
    if status < 200 or status >= 300:
        raise HostedEnrollmentTransportError(
            f"Reviewed candidate source upload returned HTTP {status}"
        )


def _model_manifest_contract(manifest: object) -> object:
    if not isinstance(manifest, dict):
        return manifest
    return {key: value for key, value in manifest.items() if key != "sourceMediaManifestHash"}


def _cloud_identity_enabled(record: object) -> bool:
    """Legacy cloud identities predate suspension and are active by default."""
    return not isinstance(record, dict) or record.get("enabled") is not False


def _apply_cloud_enabled_to_store(store: Any, label: str, cloud: dict[str, Any]) -> bool:
    record = next((item for item in store.records if item.label == label), None)
    if record is None:
        return False
    desired = _cloud_identity_enabled(cloud)
    if bool(getattr(record, "enabled", True)) == desired:
        return False
    store.set_enabled(label, desired)
    return True


def _apply_cloud_role_to_store(store: Any, label: str, cloud: dict[str, Any]) -> bool:
    record = next((item for item in store.records if item.label == label), None)
    if record is None:
        return False
    desired = normalize_identity_roles(cloud.get("roles", cloud.get("role")))
    if tuple(getattr(record, "roles", ())) == desired:
        return False
    store.set_roles(label, desired)
    return True


def _identity_payload(
    label: str,
    embeddings: list[object],
    *,
    model_manifest: dict[str, Any] | None = None,
    samples: list[Any] | None = None,
) -> dict[str, Any]:
    unique: dict[str, tuple[list[float], dict[str, Any] | None]] = {}
    sample_by_embedding: dict[str, Any] = {}
    if samples:
        for sample in samples:
            sample_by_embedding[_embedding_key(sample.embedding)] = sample
    for embedding in embeddings:
        values = np.asarray(embedding, dtype=np.float32).reshape(-1)
        key = _embedding_key(values)
        sample = sample_by_embedding.get(key)
        provenance = None
        if sample is not None:
            metadata = {
                remote: getattr(sample, local)
                for remote, local in _SAMPLE_METADATA_FIELDS
                if getattr(sample, local, None) is not None
            }
            provenance = {
                "embeddingKey": key,
                "role": "derived_centroid" if sample.is_template else "sample",
                **({"sourceSessionId": sample.source_session_id} if sample.source_session_id else {}),
                **({"sourceObjectKey": sample.source_object_key} if sample.source_object_key else {}),
                **({"sourceSha256": sample.source_sha256} if sample.source_sha256 else {}),
                **({"sourceMediaManifestHash": sample.source_media_manifest_hash}
                   if sample.source_media_manifest_hash else {}),
                **({"sampleMetadata": metadata} if metadata else {}),
            }
        unique[key] = (values.tolist(), provenance)
    entries = list(unique.items())[-_MAX_SYNC_EMBEDDINGS:]
    keys = [key for key, _embedding in entries]
    payload: dict[str, Any] = {
        "label": label,
        "embeddings": [embedding for _key, (embedding, _provenance) in entries],
        "embeddingKeys": keys,
        "contentHash": hashlib.sha256("\n".join(keys).encode("ascii")).hexdigest(),
    }
    provenance = [value[1] for _key, value in entries]
    if any(item is not None for item in provenance):
        payload["embeddingProvenance"] = [
            item if item is not None else {"embeddingKey": key, "role": "sample"}
            for key, item in zip(keys, provenance, strict=True)
        ]
    if model_manifest is not None:
        identity_manifest = dict(model_manifest)
        source_manifest_hash = source_media_manifest_hash_for_samples(samples)
        if source_manifest_hash:
            identity_manifest["sourceMediaManifestHash"] = source_manifest_hash
        else:
            identity_manifest.pop("sourceMediaManifestHash", None)
        payload["modelManifest"] = identity_manifest
    return payload


def _is_source_backed_identity(payload: dict[str, Any] | None) -> bool:
    """Whether a payload is safe to publish as a full enrollment replacement."""
    if not payload:
        return False
    manifest = payload.get("modelManifest")
    source_hash = manifest.get("sourceMediaManifestHash") if isinstance(manifest, dict) else None
    keys = payload.get("embeddingKeys")
    provenance = payload.get("embeddingProvenance")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        return False
    if not isinstance(keys, list) or not isinstance(provenance, list) or len(keys) != len(provenance):
        return False
    for entry in provenance:
        if not isinstance(entry, dict):
            return False
        if entry.get("sourceMediaManifestHash") != source_hash or not entry.get("sourceSessionId"):
            return False
        if entry.get("role") == "sample" and (
            not entry.get("sourceObjectKey") or not isinstance(entry.get("sourceSha256"), str)
            or len(entry["sourceSha256"]) != 64
        ):
            return False
    return True


def _samples_from_source_backed_identity(payload: dict[str, Any]) -> list[EnrollmentSample]:
    """Rehydrate source metadata when cloud publish won a local-save race."""
    embeddings = payload.get("embeddings")
    keys = payload.get("embeddingKeys")
    provenance = payload.get("embeddingProvenance")
    if not isinstance(embeddings, list) or not isinstance(keys, list) or not isinstance(provenance, list):
        raise ValueError("Source-backed cloud identity has incomplete vector metadata")
    if len(embeddings) != len(keys) or len(provenance) != len(keys):
        raise ValueError("Source-backed cloud identity has misaligned vector metadata")
    provenance_by_key = {entry.get("embeddingKey"): entry for entry in provenance if isinstance(entry, dict)}
    samples: list[EnrollmentSample] = []
    for key, embedding in zip(keys, embeddings, strict=True):
        if _embedding_key(embedding) != key:
            raise ValueError("Source-backed cloud identity failed embedding integrity validation")
        entry = provenance_by_key.get(key)
        if entry is None:
            raise ValueError("Source-backed cloud identity is missing vector provenance")
        samples.append(
            EnrollmentSample(
                embedding=np.asarray(embedding, dtype=np.float32),
                is_template=entry.get("role") == "derived_centroid",
                source_session_id=entry.get("sourceSessionId"),
                source_object_key=entry.get("sourceObjectKey"),
                source_sha256=entry.get("sourceSha256"),
                source_media_manifest_hash=entry.get("sourceMediaManifestHash"),
                **{
                    local: entry["sampleMetadata"][remote]
                    for remote, local in _SAMPLE_METADATA_FIELDS
                    if remote in (entry.get("sampleMetadata") or {})
                },
            )
        )
    return samples


def sync_enrollment_identities(
    client: ConvexHttpClient,
    runtime: EnrollmentRuntime,
    token: str | None,
    *,
    cloud_snapshot: dict[str, Any] | None = None,
) -> int:
    """Converge backend-specific matching templates without uploading raw enrollment media."""
    if not token:
        return 0

    if cloud_snapshot is None:
        cloud_snapshot = client.query(
            "identitySync:snapshotForWorker",
            {"workerToken": token},
        )
    cloud_deletions = cloud_snapshot.get("deletions", [])
    deleted_keys = {
        (str(record["embeddingBackend"]), str(record["label"]))
        for record in cloud_deletions
    }
    changed_identities = 0
    registry_changed = False
    with runtime.enrollment_lock:
        runtime._reload_enrollment_registry_if_changed_locked()
        for backend, label in deleted_keys:
            store = runtime.enrollment_registry.stores.get(backend)
            if store is not None and store.delete(label):
                registry_changed = True
                changed_identities += 1
        local_payloads = {
            backend: {
                record.label: _identity_payload(
                    record.label,
                    list(record.embeddings),
                    model_manifest=store.model_manifest,
                    samples=record.samples,
                )
                for record in store.records
                if record.embeddings and (backend, record.label) not in deleted_keys
            }
            for backend, store in runtime.enrollment_registry.stores.items()
        }

    cloud_records = cloud_snapshot.get("identities", [])
    cloud_by_backend: dict[str, dict[str, dict[str, Any]]] = {}
    for record in cloud_records:
        backend = str(record["embeddingBackend"])
        cloud_by_backend.setdefault(backend, {})[str(record["label"])] = record

    for backend in sorted(set(local_payloads) | set(cloud_by_backend)):
        cloud_by_label = cloud_by_backend.get(backend, {})
        labels = sorted(set(local_payloads.get(backend, {})) | set(cloud_by_label))
        for label in labels:
            if (backend, label) in deleted_keys:
                continue
            local = local_payloads.get(backend, {}).get(label)
            cloud = cloud_by_label.get(label)
            if local is not None and cloud is not None:
                local_manifest = local.get("modelManifest")
                cloud_manifest = cloud.get("modelManifest")
                if (local_manifest is not None and cloud_manifest is not None
                    and _model_manifest_contract(local_manifest) != _model_manifest_contract(cloud_manifest)):
                    raise ValueError(f"Cloud identity '{label}' has incompatible model manifest metadata")
            local_keys = set(local["embeddingKeys"]) if local is not None else set()
            cloud_keys = set(cloud.get("embeddingKeys", [])) if cloud is not None else set()

            source_backed = _is_source_backed_identity(local)
            if source_backed and (
                cloud is None
                or local_keys != cloud_keys
                or local.get("modelManifest") != cloud.get("modelManifest")
                or local.get("embeddingProvenance") != cloud.get("embeddingProvenance")
            ):
                cloud = client.mutation(
                    "identitySync:replaceForWorker",
                    {
                        "embeddingBackend": backend,
                        **local,
                        "workerToken": token,
                    },
                )
                if cloud is None:
                    continue
                cloud_keys = set(cloud.get("embeddingKeys", []))
                changed_identities += 1
            elif not source_backed and cloud is not None and _is_source_backed_identity(cloud):
                # Cloud replacement commits before local save; never merge stale local vectors back.
                with runtime.enrollment_lock:
                    store = runtime.enrollment_registry.get_store(backend)
                    store.model_manifest = dict(cloud["modelManifest"])
                    store.replace_samples(
                        label,
                        _samples_from_source_backed_identity(cloud),
                        backend,
                    )
                    _apply_cloud_enabled_to_store(store, label, cloud)
                    _apply_cloud_role_to_store(store, label, cloud)
                registry_changed = True
                changed_identities += 1
                continue
            elif local is not None and not local_keys.issubset(cloud_keys):
                cloud = client.mutation(
                    "identitySync:mergeForWorker",
                    {
                        "embeddingBackend": backend,
                        **local,
                        "workerToken": token,
                    },
                )
                if cloud is None:
                    continue
                cloud_keys = set(cloud.get("embeddingKeys", []))
                changed_identities += 1

            if cloud is None or not cloud_keys:
                continue
            cloud_embeddings = cloud.get("embeddings", [])
            cloud_embedding_keys = cloud.get("embeddingKeys", [])
            if len(cloud_embeddings) != len(cloud_embedding_keys):
                raise ValueError(f"Cloud identity '{label}' has mismatched embedding metadata")
            missing_embeddings: list[np.ndarray] = []
            for key, embedding in zip(cloud_embedding_keys, cloud_embeddings):
                if _embedding_key(embedding) != key:
                    raise ValueError(f"Cloud identity '{label}' failed embedding integrity validation")
                if key not in local_keys:
                    missing_embeddings.append(np.asarray(embedding, dtype=np.float32))
            if not missing_embeddings:
                with runtime.enrollment_lock:
                    store = runtime.enrollment_registry.get_store(backend)
                    if cloud.get("modelManifest") is not None:
                        if store.model_manifest is None:
                            store.model_manifest = dict(cloud["modelManifest"])
                            registry_changed = True
                    metadata_changed = _apply_cloud_enabled_to_store(store, label, cloud)
                    metadata_changed = _apply_cloud_role_to_store(store, label, cloud) or metadata_changed
                    if metadata_changed:
                        registry_changed = True
                        changed_identities += 1
                continue
            with runtime.enrollment_lock:
                store = runtime.enrollment_registry.get_store(backend)
                store.upsert_embeddings(label, missing_embeddings, backend)
                if store.model_manifest is None and cloud.get("modelManifest") is not None:
                    store.model_manifest = dict(cloud["modelManifest"])
                _apply_cloud_enabled_to_store(store, label, cloud)
                _apply_cloud_role_to_store(store, label, cloud)
            local_keys.update(_embedding_key(embedding) for embedding in missing_embeddings)
            registry_changed = True
            changed_identities += 1

    if registry_changed:
        with runtime.enrollment_lock:
            runtime._save_enrollment_registry_locked()
    return changed_identities


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def _hosted_enrollment_env(env_paths: list[Path] | None = None) -> dict[str, str]:
    values: dict[str, str] = {}
    paths = [
        ROOT_DIR / ".env.local",
        ROOT_DIR / ".codex" / "jetson.env",
        ROOT_DIR / "ui" / "web" / ".env.local",
        ROOT_DIR / "backend" / ".env.local",
    ] if env_paths is None else env_paths
    for path in paths:
        values.update(_read_env_file(path))
    values.update({key: value for key, value in os.environ.items() if value})
    return values


def download_frame(url: str, target: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    written = 0
    try:
        with urlopen(url, timeout=30) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > _MAX_ENROLLMENT_FRAME_BYTES:
                raise ValueError("Enrollment frame exceeds the 16 MiB download limit")
            with target.open("wb") as output:
                while chunk := response.read(256 * 1024):
                    written += len(chunk)
                    if written > _MAX_ENROLLMENT_FRAME_BYTES:
                        raise ValueError("Enrollment frame exceeds the 16 MiB download limit")
                    digest.update(chunk)
                    output.write(chunk)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise HostedEnrollmentTransportError(f"Unable to download enrollment frame: {exc}") from exc
    return {"sha256": digest.hexdigest(), "size_bytes": written}


_GUIDANCE_NUMERIC_FIELDS = (
    "yaw",
    "pitch",
    "roll",
    "centerOffset",
    "scale",
    "brightnessMean",
    "brightnessStd",
    "blurScore",
    "stability",
    "faceCount",
    "holdProgress",
    "relativeYaw",
    "relativePitch",
    "relativeRoll",
    "sequenceProgress",
    "qualityScore",
)


def _compact_guidance_metadata(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    guidance: dict[str, Any] = {}
    pose_bucket = str(value.get("poseBucket") or "").strip()
    if pose_bucket:
        guidance["poseBucket"] = pose_bucket
    for field in _GUIDANCE_NUMERIC_FIELDS:
        raw = value.get(field)
        if isinstance(raw, bool):
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError):
            continue
        guidance[field] = number
    for field in ("guideOk", "neutralCalibrated", "captureEligible", "poseTrusted"):
        if isinstance(value.get(field), bool):
            guidance[field] = value[field]
    phase = str(value.get("phase") or "").strip()
    if phase:
        guidance["phase"] = phase[:64]
    return guidance or None


def _browser_pose_metadata_trusted(bucket: str, guidance: dict[str, Any] | None) -> bool:
    """Trust browser pose labels only when their capture evidence is complete."""
    if guidance is None or guidance.get("guideOk") is not True:
        return False
    if int(round(float(guidance.get("faceCount") or 0.0))) != 1:
        return False
    guidance_bucket = str(guidance.get("poseBucket") or "").strip()
    if guidance_bucket == "up":
        guidance_bucket = "vertical"
    if guidance_bucket != bucket:
        return False
    if guidance.get("poseTrusted") is False or guidance.get("captureEligible") is False:
        return False
    neutral_calibrated = guidance.get("neutralCalibrated") is True
    if neutral_calibrated:
        if guidance.get("poseTrusted") is not True or guidance.get("captureEligible") is not True:
            return False
        legacy_relative = all(
            field in guidance
            for field in ("brightnessMean", "brightnessStd", "stability")
        )
        try:
            blur = float(guidance["blurScore"])
            center = float(guidance["centerOffset"])
            scale = float(guidance["scale"])
            pose_yaw = float(guidance["relativeYaw"])
            pose_pitch = float(guidance["relativePitch"])
            pose_roll = float(guidance["relativeRoll"])
        except (KeyError, TypeError, ValueError):
            return False
        # Match browser's 60 inner-face focus floor; browser metadata owns pose checks.
        if blur < (28.0 if legacy_relative else 60.0) or center > 0.22 or not (0.20 <= scale <= 0.68):
            return False
        if legacy_relative:
            try:
                brightness = float(guidance["brightnessMean"])
                contrast = float(guidance["brightnessStd"])
                stability = float(guidance["stability"])
            except (KeyError, TypeError, ValueError):
                return False
            if not (65.0 <= brightness <= 215.0 and contrast >= 18.0 and stability <= 0.012):
                return False
        if not legacy_relative:
            if abs(pose_roll) > 15.0:
                return False
            if bucket == "frontal":
                return abs(pose_yaw) <= 10.0 and abs(pose_pitch) <= 14.0
            if bucket == "left_34":
                return -30.0 <= pose_yaw <= -20.0 and abs(pose_pitch) <= 14.0
            if bucket == "right_34":
                return 20.0 <= pose_yaw <= 30.0 and abs(pose_pitch) <= 14.0
            if bucket == "vertical":
                return pitch_matches_vertical_target(pose_pitch, bucket) and abs(pose_yaw) <= 14.0
            if bucket == "left":
                return pose_yaw <= -32.0 and abs(pose_pitch) <= 24.0
            if bucket == "right":
                return pose_yaw >= 32.0 and abs(pose_pitch) <= 24.0
            if bucket == "down":
                return pitch_matches_vertical_target(pose_pitch, bucket) and abs(pose_yaw) <= 24.0
            return False
    else:
        try:
            brightness = float(guidance["brightnessMean"])
            contrast = float(guidance["brightnessStd"])
            blur = float(guidance["blurScore"])
            stability = float(guidance["stability"])
            center = float(guidance["centerOffset"])
            scale = float(guidance["scale"])
        except (KeyError, TypeError, ValueError):
            return False
        if not (65.0 <= brightness <= 215.0 and contrast >= 18.0 and blur >= 28.0):
            return False
        if center > 0.22 or not (0.20 <= scale <= 0.68) or stability > 0.05:
            return False
        try:
            pose_yaw = float(guidance["yaw"])
            pose_pitch = float(guidance["pitch"])
            pose_roll = float(guidance["roll"])
        except (KeyError, TypeError, ValueError):
            return False

    if abs(pose_roll) > 20.0:
        return False
    if bucket == "frontal":
        return abs(pose_yaw) <= 14.0 and abs(pose_pitch) <= 16.0
    if bucket == "left_34":
        return -36.0 <= pose_yaw <= -12.0 and abs(pose_pitch) <= 22.0
    if bucket == "left":
        return pose_yaw <= -32.0 and abs(pose_pitch) <= 24.0
    if bucket == "right_34":
        return 12.0 <= pose_yaw <= 36.0 and abs(pose_pitch) <= 22.0
    if bucket == "right":
        return pose_yaw >= 32.0 and abs(pose_pitch) <= 24.0
    if bucket in {"vertical", "down"}:
        return pitch_matches_vertical_target(pose_pitch, bucket) and abs(pose_yaw) <= 24.0
    return False


def _download_verified_frame(
    *,
    frame: dict[str, Any],
    download: dict[str, Any],
    expected: dict[str, Any],
    frame_path: Path,
    session_id: str,
    source_manifest_hash: str | None,
) -> tuple[Path, dict[str, Any]]:
    digest = download_frame(str(download["url"]), frame_path)
    if expected.get("status") != "verified":
        raise RuntimeError("Enrollment source verification changed during download")
    if digest["sha256"] != expected.get("sha256") or digest["size_bytes"] != expected.get("sizeBytes"):
        raise RuntimeError("Enrollment source bytes changed after verification")
    return frame_path, {
        "sessionId": session_id,
        "objectKey": str(frame["objectKey"]),
        "sha256": str(expected["sha256"]),
        "sourceMediaManifestHash": source_manifest_hash,
    }


def _frame_has_supported_processing_derivative(frame: dict[str, Any]) -> bool:
    return bool(
        frame.get("processingObjectKey")
        and frame.get("processingUploadedAt")
        and frame.get("processingVariant") == _PROCESSING_FRAME_VARIANT
        and isinstance(frame.get("processingSizeBytes"), (int, float))
        and int(frame["processingSizeBytes"]) > 0
        and isinstance(frame.get("processingSha256"), str)
        and len(str(frame["processingSha256"])) == 64
    )


def _download_processing_frame(
    *,
    frame: dict[str, Any],
    download: dict[str, Any],
    expected_source: dict[str, Any],
    frame_path: Path,
    session_id: str,
    source_manifest_hash: str | None,
) -> tuple[Path, dict[str, Any]]:
    digest = download_frame(str(download["url"]), frame_path)
    expected_hash = str(frame.get("processingSha256") or "").lower()
    expected_size = int(frame.get("processingSizeBytes") or 0)
    if digest["sha256"] != expected_hash or digest["size_bytes"] != expected_size:
        raise RuntimeError("Enrollment processing derivative failed integrity verification")
    if expected_source.get("status") != "verified":
        raise RuntimeError("Enrollment source verification changed during derivative download")
    return frame_path, {
        "sessionId": session_id,
        "objectKey": str(frame["objectKey"]),
        "sha256": str(expected_source["sha256"]),
        "sourceMediaManifestHash": source_manifest_hash,
    }


def _download_session_frames(
    *,
    client: ConvexHttpClient,
    frames: list[dict[str, Any]],
    verification_by_key: dict[str, dict[str, Any]],
    session_id: str,
    token: str | None,
    source_manifest_hash: str | None,
    temp_path: Path,
    use_processing_derivatives: bool,
) -> tuple[list[Path], list[dict[str, Any]]]:
    object_keys = [
        str(frame["processingObjectKey"] if use_processing_derivatives else frame["objectKey"])
        for frame in frames
    ]
    downloads = client.action(
        "r2:createFrameDownloadUrls",
        {
            "sessionId": session_id,
            "objectKeys": object_keys,
            **worker_args(token),
        },
    )
    downloads_by_key = {
        str(download["objectKey"]): download
        for download in downloads["downloads"]
    }
    plans: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        source_key = str(frame["objectKey"])
        expected = verification_by_key.get(source_key)
        selected_key = str(
            frame["processingObjectKey"] if use_processing_derivatives else source_key
        )
        download = downloads_by_key.get(selected_key)
        if download is None or expected is None:
            raise RuntimeError("Enrollment frame download plan is incomplete")
        plans.append(
            {
                "frame": frame,
                "download": download,
                "expected_source": expected,
                "frame_path": temp_path
                / (
                    f"processing_{index:03d}.jpg"
                    if use_processing_derivatives
                    else f"source_{index:03d}.jpg"
                ),
            }
        )

    worker_count = min(_MAX_PARALLEL_FRAME_DOWNLOADS, len(plans))
    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="EnrollmentDownload",
    ) as executor:
        if use_processing_derivatives:
            futures = [
                executor.submit(
                    _download_processing_frame,
                    frame=plan["frame"],
                    download=plan["download"],
                    expected_source=plan["expected_source"],
                    frame_path=plan["frame_path"],
                    session_id=session_id,
                    source_manifest_hash=source_manifest_hash,
                )
                for plan in plans
            ]
        else:
            futures = [
                executor.submit(
                    _download_verified_frame,
                    frame=plan["frame"],
                    download=plan["download"],
                    expected=plan["expected_source"],
                    frame_path=plan["frame_path"],
                    session_id=session_id,
                    source_manifest_hash=source_manifest_hash,
                )
                for plan in plans
            ]
        downloaded = [future.result() for future in futures]
    return [item[0] for item in downloaded], [item[1] for item in downloaded]


def timeline_from_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not frames:
        return []
    duration_seconds = max(1.0, len(frames) * 0.35)
    timeline: list[dict[str, Any]] = []
    # Keep synthetic pose windows in reserved object-key order, not upload timestamp order.
    for index, frame in enumerate(frames):
        timestamp_ms = (index / max(len(frames) - 1, 1)) * duration_seconds * 1000.0
        previous_timestamp_ms = (
            ((index - 1) / max(len(frames) - 1, 1)) * duration_seconds * 1000.0
            if index > 0
            else timestamp_ms - 700.0
        )
        next_timestamp_ms = (
            ((index + 1) / max(len(frames) - 1, 1)) * duration_seconds * 1000.0
            if index < len(frames) - 1
            else timestamp_ms + 700.0
        )
        bucket = str(frame.get("poseBucket") or "").strip()
        if not bucket:
            continue
        guidance = _compact_guidance_metadata(frame.get("guidance"))
        item = {
            "bucket": bucket,
            "start_ms": max(0.0, (previous_timestamp_ms + timestamp_ms) / 2.0),
            "end_ms": max(timestamp_ms + 1.0, (timestamp_ms + next_timestamp_ms) / 2.0),
            "trusted_pose": _browser_pose_metadata_trusted(bucket, guidance),
        }
        if guidance is not None:
            item["guidance"] = guidance
        timeline.append(
            item
        )
    return timeline


def update_processing_status(
    client: ConvexHttpClient,
    *,
    session_id: str,
    token: str | None,
    status: str,
    accepted_count: int | None = None,
    saved_embedding_count: int | None = None,
    template_embedding_count: int | None = None,
    quality_score: float | None = None,
    latest_rejection_reason: str | None = None,
    error: str | None = None,
    processing_claim_id: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "sessionId": session_id,
        "status": status,
        **worker_args(token),
    }
    if accepted_count is not None:
        payload["acceptedCount"] = accepted_count
    if saved_embedding_count is not None:
        payload["savedEmbeddingCount"] = saved_embedding_count
    if template_embedding_count is not None:
        payload["templateEmbeddingCount"] = template_embedding_count
    if quality_score is not None:
        payload["qualityScore"] = quality_score
    if latest_rejection_reason is not None:
        payload["latestRejectionReason"] = latest_rejection_reason
    if error is not None:
        payload["error"] = error
    if processing_claim_id is not None:
        payload["processingClaimId"] = processing_claim_id
    client.mutation("enrollment:updateProcessingStatus", payload)


def renew_processing_claim(
    client: ConvexHttpClient,
    *,
    session_id: str,
    token: str | None,
    claim_id: str,
) -> None:
    renewed = client.mutation(
        "enrollment:renewProcessingClaimForWorker",
        {
            "sessionId": session_id,
            "claimId": claim_id,
            **worker_args(token),
        },
    )
    if not renewed or not renewed.get("renewed"):
        status = "unknown" if not renewed else str(renewed.get("status") or "unknown")
        raise HostedEnrollmentAlreadyClaimed(
            f"Enrollment session {session_id} lost its processing claim (status={status})"
        )


def _discard_staged_enrollment_store(runtime: EnrollmentRuntime) -> None:
    discard = getattr(runtime, "discard_staged_enrollment_store", None)
    if callable(discard):
        discard()


def process_uploaded_session(
    client: ConvexHttpClient,
    runtime: EnrollmentRuntime,
    session_id: str,
    token: str | None,
    shared_embedder=None,
    claim_id: str | None = None,
) -> dict[str, Any]:
    processing_started = time.perf_counter()
    claim_id = claim_id or uuid.uuid4().hex
    session = client.query(
        "enrollment:getSessionForWorker",
        {"sessionId": session_id, **worker_args(token)},
    )
    if session is None:
        raise RuntimeError(f"Convex session {session_id} was not found")
    frames = [frame for frame in session.get("frames", []) if frame.get("uploaded")]
    if not frames:
        raise RuntimeError("Uploaded session has no uploaded frame records")

    claim = client.mutation(
        "enrollment:claimUploadedSessionForWorker",
        {"sessionId": session_id, "claimId": claim_id, **worker_args(token)},
    )
    if not claim or not claim.get("claimed"):
        status = "unknown" if not claim else str(claim.get("status") or "unknown")
        raise HostedEnrollmentAlreadyClaimed(
            f"Enrollment session {session_id} is already {status}"
        )
    claimed_at = time.perf_counter()

    source_verification = client.action(
        "r2:verifySourceMediaForWorker",
        {"sessionId": session_id, **worker_args(token)},
    )
    if source_verification.get("sourceMediaState") != "verified":
        raise RuntimeError(
            "Enrollment source media failed integrity verification: "
            f"state={source_verification.get('sourceMediaState')}, "
            f"missing={source_verification.get('missingCount', 0)}, "
            f"corrupt={source_verification.get('corruptCount', 0)}"
        )
    verification_by_key = {
        str(result["objectKey"]): result
        for result in source_verification.get("results", [])
    }
    verified_at = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"smartcampus-enroll-{session_id}-") as temp_dir:
        temp_path = Path(temp_dir)
        use_processing_derivatives = all(
            _frame_has_supported_processing_derivative(frame)
            for frame in frames
        )
        try:
            frame_paths, source_metadata = _download_session_frames(
                client=client,
                frames=frames,
                verification_by_key=verification_by_key,
                session_id=session_id,
                token=token,
                source_manifest_hash=source_verification.get("sourceMediaManifestHash"),
                temp_path=temp_path,
                use_processing_derivatives=use_processing_derivatives,
            )
        except Exception as exc:
            if not use_processing_derivatives:
                raise
            logger.warning(
                "Enrollment %s processing derivatives were unavailable; falling back to verified sources: %s",
                session_id,
                exc,
            )
            use_processing_derivatives = False
            frame_paths, source_metadata = _download_session_frames(
                client=client,
                frames=frames,
                verification_by_key=verification_by_key,
                session_id=session_id,
                token=token,
                source_manifest_hash=source_verification.get("sourceMediaManifestHash"),
                temp_path=temp_path,
                use_processing_derivatives=False,
            )
        downloaded_at = time.perf_counter()

        config = default_enrollment_config(runtime)
        store = runtime.store_for_config(config)
        local_store_committed = False
        try:
            result = enroll_from_frame_files(
                frame_paths=frame_paths,
                label=str(session["studentId"]),
                config=config,
                store=store,
                challenge_timeline=timeline_from_frames(frames),
                trust_challenge_pose=True,
                shared_embedder=shared_embedder,
                frame_source_metadata=source_metadata,
            )
            if result.status != "completed" and use_processing_derivatives:
                logger.info(
                    "Enrollment %s did not pass from the max-720px processing derivatives; "
                    "retrying once from the verified source photos",
                    session_id,
                )
                frame_paths, source_metadata = _download_session_frames(
                    client=client,
                    frames=frames,
                    verification_by_key=verification_by_key,
                    session_id=session_id,
                    token=token,
                    source_manifest_hash=source_verification.get("sourceMediaManifestHash"),
                    temp_path=temp_path,
                    use_processing_derivatives=False,
                )
                result = enroll_from_frame_files(
                    frame_paths=frame_paths,
                    label=str(session["studentId"]),
                    config=config,
                    store=store,
                    challenge_timeline=timeline_from_frames(frames),
                    trust_challenge_pose=True,
                    shared_embedder=shared_embedder,
                    frame_source_metadata=source_metadata,
                )
                use_processing_derivatives = False
            if result.status == "completed" and result.accepted_samples:
                store.model_manifest = build_embedding_model_manifest(
                    backend_namespace=result.embedding_backend,
                    model_path=config.model.adaface_model_path,
                    embedding_dimension=int(np.asarray(result.accepted_samples[0].embedding).size),
                )
                source_manifest_hash = store.source_media_manifest_hash()
                if source_manifest_hash:
                    store.model_manifest["sourceMediaManifestHash"] = source_manifest_hash

            payload = video_enrollment_result_payload(result, store)
            if result.status == "completed":
                # Renew lease right before publishing so a reclaimed worker fails before mutating state.
                renew_processing_claim(
                    client,
                    session_id=session_id,
                    token=token,
                    claim_id=claim_id,
                )
                if token:
                    record = next((item for item in store.records if item.label == result.label), None)
                    if record is None:
                        raise RuntimeError("Completed enrollment did not produce a local identity record")
                    identity = _identity_payload(
                        record.label,
                        list(record.embeddings),
                        model_manifest=store.model_manifest,
                        samples=record.samples,
                    )
                    if not _is_source_backed_identity(identity):
                        raise RuntimeError("Completed enrollment is missing source-media provenance")
                    client.mutation(
                        "identitySync:replaceForWorker",
                        {
                            "embeddingBackend": result.embedding_backend,
                            **identity,
                            "workerToken": token,
                        },
                    )
                update_processing_status(
                    client,
                    session_id=session_id,
                    token=token,
                    status="completed",
                    accepted_count=result.accepted_count,
                    saved_embedding_count=result.saved_embedding_count,
                    template_embedding_count=result.template_embedding_count,
                    quality_score=payload.get("quality_score"),
                    processing_claim_id=claim_id,
                )
                try:
                    with runtime.enrollment_lock:
                        runtime._save_enrollment_registry_locked()
                    local_store_committed = True
                except Exception as exc:
                    logger.warning(
                        "Enrollment %s completed in the cloud but local registry commit failed; "
                        "identity convergence will retry it: %s",
                        session_id,
                        exc,
                    )
                frontal_sample = next(
                    (
                        sample
                        for sample in result.accepted_samples
                        if sample.bucket == "frontal" and sample.face_crop is not None
                    ),
                    None,
                )
                if frontal_sample is not None:
                    try:
                        saved_path = save_profile_image(
                            result.label,
                            frontal_sample.face_crop,
                            registry_path=runtime.registry_path,
                        )
                        if saved_path is None:
                            raise RuntimeError("frontal enrollment crop could not be encoded")
                        logger.info("Saved local profile thumbnail for %s", result.label)
                    except Exception as exc:
                        logger.warning(
                            "Enrollment %s completed without a local profile thumbnail: %s",
                            result.label,
                            exc,
                        )
            else:
                update_processing_status(
                    client,
                    session_id=session_id,
                    token=token,
                    status="failed",
                    accepted_count=result.accepted_count,
                    saved_embedding_count=result.saved_embedding_count,
                    template_embedding_count=result.template_embedding_count,
                    quality_score=payload.get("quality_score"),
                    latest_rejection_reason=result.latest_rejection_reason,
                    error=result.latest_rejection_reason,
                    processing_claim_id=claim_id,
                )

            embedded_at = time.perf_counter()
            payload["phase_seconds"] = {
                "claim": round(claimed_at - processing_started, 3),
                "verify": round(verified_at - claimed_at, 3),
                "download": round(downloaded_at - verified_at, 3),
                "embed_and_commit": round(embedded_at - downloaded_at, 3),
            }
            payload["processing_derivative_used"] = use_processing_derivatives
            payload["processing_seconds"] = round(embedded_at - processing_started, 3)
        finally:
            if not local_store_committed:
                _discard_staged_enrollment_store(runtime)

    logger.info(
        "Enrollment %s processed in %.3fs phases=%s",
        session_id,
        float(payload["processing_seconds"]),
        json.dumps(payload["phase_seconds"], separators=(",", ":")),
    )
    return payload


def process_uploaded_sessions(
    client: ConvexHttpClient,
    runtime: EnrollmentRuntime,
    token: str | None,
    sessions: list[dict[str, Any]],
    *,
    shared_embedder=None,
    allow_embedder_creation: bool = True,
) -> int:
    """Process a bounded enrollment queue snapshot supplied by Convex."""
    processed = 0
    owns_embedder = False
    if sessions and shared_embedder is None and allow_embedder_creation:
        try:
            from pipeline.runtime.backends import create_face_embedder
            config = default_enrollment_config(runtime)
            shared_embedder = create_face_embedder(config)
            owns_embedder = True
        except Exception as exc:
            print(f"[convex-enrollment] could not pre-build embedder, falling back to per-session: {exc}")
    if sessions and shared_embedder is None and not allow_embedder_creation:
        return 0
    try:
        for session in sessions:
            session_id = session["_id"]
            claim_id = uuid.uuid4().hex
            try:
                payload = process_uploaded_session(
                    client,
                    runtime,
                    session_id,
                    token,
                    shared_embedder=shared_embedder,
                    claim_id=claim_id,
                )
                print(
                    f"[convex-enrollment] {session_id} {payload['status']} "
                    f"label={payload['registered_label']} accepted={payload['accepted_count']}/{payload['target_count']} "
                    f"saved={payload['saved_embedding_count']} "
                    f"elapsed={payload['processing_seconds']:.3f}s"
                    + (
                        f" reason={payload['latest_rejection_reason']}"
                        if payload.get("latest_rejection_reason")
                        else ""
                    )
                )
                processed += 1
            except HostedEnrollmentAlreadyClaimed as exc:
                print(f"[convex-enrollment] {session_id} skipped: {exc}")
                continue
            except HostedEnrollmentTransportError as exc:
                try:
                    client.mutation(
                        "enrollment:retrySessionForWorker",
                        {
                            "sessionId": session_id,
                            "claimId": claim_id,
                            **worker_args(token),
                        },
                    )
                except Exception as defer_exc:
                    print(f"[convex-enrollment] {session_id} deferral check: {defer_exc}")
                print(f"[convex-enrollment] {session_id} deferred: {exc}")
                raise
            except Exception as exc:
                update_processing_status(
                    client,
                    session_id=session_id,
                    token=token,
                    status="failed",
                    latest_rejection_reason=str(exc),
                    error=str(exc),
                    processing_claim_id=claim_id,
                )
                print(f"[convex-enrollment] {session_id} failed: {exc}")
                processed += 1
    finally:
        # Never empty CUDA cache on a borrowed live embedder.
        if owns_embedder:
            close_embedder = getattr(shared_embedder, "close", None)
            if callable(close_embedder):
                close_embedder()
            del shared_embedder
    return processed


class HostedEnrollmentSync:
    def __init__(
        self,
        *,
        runtime: EnrollmentRuntime,
        convex_url: str,
        worker_token: str | None = None,
        retry_seconds: float = 2.0,
        limit: int = 3,
        logger: Callable[[str], None] | None = None,
        max_backoff_seconds: float = _MAX_RETRY_BACKOFF_SECONDS,
        subscription_client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.runtime = runtime
        self.convex_url = convex_url.rstrip("/")
        self.worker_token = worker_token
        self.base_retry_seconds = max(0.5, float(retry_seconds))
        self.limit = max(1, int(limit))
        self.logger = logger or print
        self.max_backoff_seconds = max(self.base_retry_seconds, float(max_backoff_seconds))
        self.client = ConvexHttpClient(self.convex_url)
        self._subscription_client_factory = subscription_client_factory or _create_reactive_convex_client
        self._thread: threading.Thread | None = None
        self._watch_threads: list[threading.Thread] = []
        self._subscriptions: list[Any] = []
        self._subscription_lock = threading.Lock()
        self._work_condition = threading.Condition()
        self._pending_sessions: list[dict[str, Any]] | None = None
        self._sessions_generation = 0
        self._pending_identity_snapshot: dict[str, Any] | None = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._running = False
        self._last_error: str | None = None
        self._last_result: str = "idle"
        self._last_processed_count = 0
        self._last_synced_identity_count = 0
        self._consecutive_failures = 0
        self._retry_seconds = self.base_retry_seconds
        self._promoted_session_ids: deque[str] = deque(maxlen=64)

    @property
    def enabled(self) -> bool:
        return bool(self.convex_url)

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "running": self._running,
                "last_error": self._last_error,
                "last_result": self._last_result,
                "last_processed_count": self._last_processed_count,
                "last_synced_identity_count": self._last_synced_identity_count,
                "consecutive_failures": self._consecutive_failures,
                "retry_seconds": self._retry_seconds,
                "transport": "reactive",
                "convex_url": self.convex_url,
            }

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        with self._state_lock:
            self._running = True
            self._last_error = None
            self._last_result = "starting"
            self._last_processed_count = 0
            self._last_synced_identity_count = 0
            self._consecutive_failures = 0
            self._retry_seconds = self.base_retry_seconds
        self._thread = threading.Thread(target=self._run, name="HostedEnrollmentSync", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        with self._work_condition:
            self._work_condition.notify_all()
        self._unsubscribe_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(0.0, timeout))
        self._thread = None
        with self._state_lock:
            self._running = False

    def _recover_expired_claims(self) -> None:
        if not self.worker_token:
            raise RuntimeError("MODEL_WORKER_TOKEN is required for Convex worker subscriptions")
        for _ in range(10):
            result = self.client.mutation(
                "enrollment:recoverExpiredProcessingClaimsForWorker",
                {
                    "workerToken": self.worker_token,
                    "now": int(time.time() * 1000),
                    "limit": 100,
                },
            )
            recovered = int((result or {}).get("recovered", 0))
            if recovered < 100:
                return
        raise RuntimeError("Expired enrollment claim recovery exceeded 1,000 sessions")

    def _watch_query(
        self,
        path: str,
        args: dict[str, Any],
        on_update: Callable[[Any], None],
    ) -> None:
        asyncio.run(self._watch_query_async(path, args, on_update))

    async def _watch_query_async(
        self,
        path: str,
        args: dict[str, Any],
        on_update: Callable[[Any], None],
    ) -> None:
        # Use async iterator: convex-py's sync subscription blocks in Rust while holding the GIL.
        reactive_client = self._subscription_client_factory(self.convex_url)
        retry_seconds = self.base_retry_seconds
        while not self._stop_event.is_set():
            subscription = None
            try:
                subscription = reactive_client.subscribe(path, args)
                with self._subscription_lock:
                    self._subscriptions.append(subscription)
                async for value in subscription:
                    if self._stop_event.is_set():
                        return
                    on_update(value)
                    retry_seconds = self.base_retry_seconds
                if not self._stop_event.is_set():
                    raise HostedEnrollmentTransportError(f"Convex subscription {path} ended")
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                error = f"{type(exc).__name__}: {exc}"
                with self._state_lock:
                    previous_error = self._last_error
                    self._last_error = error
                    self._last_result = "error"
                    self._consecutive_failures += 1
                    self._retry_seconds = retry_seconds
                    failures = self._consecutive_failures
                if previous_error != error or failures == 1 or failures & (failures - 1) == 0:
                    self.logger(
                        f"[convex-enrollment] subscription {path} failed ({error}); "
                        f"retrying in {retry_seconds:g}s"
                    )
                await asyncio.sleep(retry_seconds)
                retry_seconds = min(self.max_backoff_seconds, retry_seconds * 2)
            finally:
                if subscription is not None:
                    with self._subscription_lock:
                        if subscription in self._subscriptions:
                            self._subscriptions.remove(subscription)
                    try:
                        subscription.unsubscribe()
                    except Exception:
                        pass

    def _queue_sessions(self, value: Any) -> None:
        sessions = [dict(item) for item in (value or [])]
        with self._work_condition:
            self._pending_sessions = sessions
            self._sessions_generation += 1
            self._work_condition.notify_all()
        with self._state_lock:
            self._last_error = None
            self._consecutive_failures = 0

    def _queue_identity_snapshot(self, value: Any) -> None:
        snapshot = dict(value or {})
        with self._work_condition:
            self._pending_identity_snapshot = snapshot
            self._work_condition.notify_all()
        with self._state_lock:
            self._last_error = None
            self._consecutive_failures = 0

    def _start_watchers(self) -> None:
        token_args = worker_args(self.worker_token)
        specs = [
            (
                "enrollment:listUploadedSessionsForWorker",
                {"limit": self.limit, **token_args},
                self._queue_sessions,
                "ConvexEnrollmentQueue",
            ),
            (
                "identitySync:snapshotForWorker",
                token_args,
                self._queue_identity_snapshot,
                "ConvexIdentitySnapshot",
            ),
        ]
        self._watch_threads = [
            threading.Thread(
                target=self._watch_query,
                args=(path, args, callback),
                name=name,
                daemon=True,
            )
            for path, args, callback, name in specs
        ]
        for thread in self._watch_threads:
            thread.start()

    def _unsubscribe_all(self) -> None:
        with self._subscription_lock:
            subscriptions = list(self._subscriptions)
        for subscription in subscriptions:
            try:
                subscription.unsubscribe()
            except Exception:
                pass

    def _join_watchers(self, timeout: float = 2.0) -> None:
        self._unsubscribe_all()
        deadline = time.monotonic() + max(0.0, float(timeout))
        for thread in self._watch_threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self._watch_threads = []

    def _process_subscribed_sessions(self, sessions: list[dict[str, Any]]) -> int | None:
        """Return None when local resource state requires a later retry."""
        with self.runtime.inference_admission_lock:
            with self._state_lock:
                promoted = set(self._promoted_session_ids)
            if promoted:
                sessions = [
                    session
                    for session in sessions
                    if str(session.get("_id") or session.get("sessionId") or "") not in promoted
                ]
            if not sessions:
                return 0
            resources = self.runtime.system_resources()
            memory_pressure = resources.get("memory_pressure")
            live_run = self.runtime.has_active_inference_jobs()
            live_embedder = self.runtime.active_face_embedder()
            if memory_pressure == "critical" or (
                memory_pressure == "warning" and live_embedder is None
            ):
                with self._state_lock:
                    self._last_result = "waiting_for_memory"
                return None
            if live_embedder is None and (live_run or is_jetson()):
                with self._state_lock:
                    self._last_result = "waiting_for_live_run"
                return None
            if live_run:
                return process_uploaded_sessions(
                    self.client,
                    self.runtime,
                    self.worker_token,
                    sessions[:1],
                    shared_embedder=live_embedder,
                    allow_embedder_creation=False,
                )
            return process_uploaded_sessions(
                self.client,
                self.runtime,
                self.worker_token,
                sessions,
            )

    def promote_candidate_profile(
        self,
        candidate_db_path: Path,
        encounter_id: str,
        label: str,
        *,
        confirmed_encounter_ids: list[str] | None = None,
        capture_ids: list[str] | None = None,
        lifecycle_profile_id: str | None = None,
        roles: list[str] | None = None,
    ) -> dict[str, Any]:
        """Publish one operator-confirmed profile as source-backed enrollment."""
        if not self.worker_token:
            raise RuntimeError("Candidate promotion requires MODEL_WORKER_TOKEN")
        normalized_label = str(label).strip()
        if not normalized_label:
            raise ValueError("label is required")
        normalized_roles = (
            list(normalize_identity_roles(roles))
            if roles is not None
            else None
        )

        export_options = {}
        if confirmed_encounter_ids is not None:
            export_options["confirmed_encounter_ids"] = confirmed_encounter_ids
        if capture_ids is not None:
            export_options["capture_ids"] = capture_ids
        if lifecycle_profile_id is not None:
            export_options["lifecycle_profile_id"] = lifecycle_profile_id
            export_options["registry_path"] = self.runtime.registry_path
        profile = candidate_profile_export(candidate_db_path, encounter_id, **export_options)
        backend_id = str(profile["backend_id"])
        active_backend = str(self.runtime._embedder_proxy.backend_id)
        if backend_id != active_backend:
            raise ValueError(
                "candidate profile backend does not match the active enrollment backend"
            )
        samples = list(profile["samples"])
        reviewed_hashes = profile["reviewed_source_sha256s"]
        cloud_identities = self.client.query(
            "identitySync:listForWorker",
            {"embeddingBackend": active_backend, **worker_args(self.worker_token)},
        )
        existing = next((item for item in cloud_identities if item.get("label") == normalized_label), None)
        if existing is not None:
            expected_keys = {_embedding_key(sample["embedding"]) for sample in samples}
            expected_sources = {str(sample["face_sha256"]) for sample in samples}
            saved_sources = {str(item.get("sourceSha256") or "") for item in existing.get("embeddingProvenance") or []}
            same_publication = (set(existing.get("embeddingKeys") or []) == expected_keys
                                and bool(saved_sources) and saved_sources.issubset(expected_sources))
            reviewed_existing = (confirmed_encounter_ids is not None and capture_ids is not None
                                 and existing.get("enabled", True))
            if not _is_source_backed_identity(existing) or not (same_publication or reviewed_existing):
                raise ValueError(f"Identity '{normalized_label}' already exists")
            if same_publication:
                sync_enrollment_identities(self.client, self.runtime, self.worker_token)
            publication_receipts = {
                (item.get("sourceSessionId"), item.get("sourceMediaManifestHash"))
                for item in existing["embeddingProvenance"]
                if item.get("sourceSessionId") and item.get("sourceMediaManifestHash")
            }
            if not publication_receipts or (same_publication and len(publication_receipts) != 1):
                raise ValueError("candidate publication does not have one canonical source session")
            source_session, source_manifest = sorted(publication_receipts)[0]
            deletion: dict[str, Any] = {"confirmed_encounter_ids": confirmed_encounter_ids} if confirmed_encounter_ids is not None else {}
            record_source_confirmations(candidate_db_path, {
                "backend_id": backend_id, "source_session_id": source_session,
                "source_media_manifest_hash": source_manifest, "reviewed_source_sha256s": reviewed_hashes,
            })
            removed = delete_candidate_profile(candidate_db_path, encounter_id, **deletion)
            return {"promoted": True, "label": normalized_label, "session_id": source_session,
                    "source_faces": len(samples), "candidate_captures_removed": removed,
                    "already_enrolled": not same_publication}
        with self.runtime.enrollment_lock:
            live_store = self.runtime.enrollment_registry.get_store(active_backend)
            if live_store.has_label(normalized_label):
                raise ValueError(f"Identity '{normalized_label}' already exists")

        if len(samples) < 2:
            raise ValueError("candidate promotion requires at least two source faces")

        session_token = uuid.uuid4().hex + uuid.uuid4().hex
        created = self.client.mutation(
            "enrollment:createSession",
            {
                "studentId": normalized_label,
                "sessionToken": session_token,
                "sourceName": "reviewed-candidate-gallery",
                "deviceLabel": "SmartCampus Jetson",
                "targetCount": len(samples),
            },
        )
        session_id = str((created or {}).get("sessionId") or "").strip()
        if not session_id:
            raise RuntimeError("Candidate promotion did not create an enrollment session")
        with self._state_lock:
            self._promoted_session_ids.append(session_id)

        upload_plan = self.client.action(
            "r2:createFrameUploadUrls",
            {
                "sessionId": session_id,
                "sessionToken": session_token,
                "frames": [
                    {
                        "contentType": "image/png",
                        "timestampMs": float(sample["timestamp_ms"]),
                    }
                    for sample in samples
                ],
            },
        )
        uploads = list((upload_plan or {}).get("uploads") or [])
        if len(uploads) != len(samples):
            raise RuntimeError("Candidate promotion upload plan is incomplete")

        def _upload_one(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
            sample, upload = pair
            payload = bytes(sample["face_png"])
            content_type = str(upload.get("contentType") or "image/png")
            _upload_signed_bytes(str(upload["url"]), payload, content_type)
            return {
                "objectKey": str(upload["objectKey"]),
                "sizeBytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }

        pairs = list(zip(samples, uploads, strict=True))
        if len(pairs) > 1:
            with ThreadPoolExecutor(max_workers=min(5, len(pairs))) as pool:
                uploaded_manifest = list(pool.map(_upload_one, pairs))
        else:
            uploaded_manifest = [_upload_one(pair) for pair in pairs]
        self.client.mutation(
            "enrollment:markFramesUploaded",
            {
                "sessionId": session_id,
                "sessionToken": session_token,
                "frames": uploaded_manifest,
            },
        )

        claim_id = uuid.uuid4().hex
        claim = self.client.mutation(
            "enrollment:claimUploadedSessionForWorker",
            {
                "sessionId": session_id,
                "claimId": claim_id,
                **worker_args(self.worker_token),
            },
        )
        if not claim or not claim.get("claimed"):
            status = "unknown" if not claim else str(claim.get("status") or "unknown")
            raise HostedEnrollmentAlreadyClaimed(
                f"Candidate promotion session {session_id} is already {status}"
            )

        local_store_committed = False
        published = False
        try:
            verification = self.client.action(
                "r2:verifySourceMediaForWorker",
                {
                    "sessionId": session_id,
                    **worker_args(self.worker_token),
                },
            )
            if verification.get("sourceMediaState") != "verified":
                raise RuntimeError(
                    "Candidate promotion source media failed integrity verification: "
                    f"state={verification.get('sourceMediaState')}, "
                    f"missing={verification.get('missingCount', 0)}, "
                    f"corrupt={verification.get('corruptCount', 0)}"
                )
            source_manifest_hash = str(
                verification.get("sourceMediaManifestHash") or ""
            )
            if len(source_manifest_hash) != 64:
                raise RuntimeError(
                    "Candidate promotion source verification did not return a manifest hash"
                )

            config = default_enrollment_config(self.runtime)
            store = self.runtime.store_for_config(config)
            enrollment_samples: list[EnrollmentSample] = []
            for sample, upload in zip(samples, uploaded_manifest, strict=True):
                quality = sample.get("quality") or {}
                enrollment_samples.append(
                    EnrollmentSample(
                        embedding=np.asarray(sample["embedding"], dtype=np.float32),
                        quality_score=(
                            None
                            if not isinstance(quality.get("quality_score"), (int, float))
                            else float(quality["quality_score"])
                        ),
                        embedding_norm=sample.get("embedding_norm"),
                        face_size=int(quality.get("min_face_side_px") or 112),
                        face_confidence=quality.get("face_confidence"),
                        blur_score=quality.get("laplacian_var"),
                        brightness_score=quality.get("mean_luma"),
                        bucket="candidate_" + str(quality.get("capture_view") or "unknown"),
                        frame_index=int(sample["frame_index"]),
                        timestamp_ms=float(sample["timestamp_ms"]),
                        source_track_id=int(sample["track_id"]),
                        source_session_id=session_id,
                        source_object_key=str(upload["objectKey"]),
                        source_sha256=str(upload["sha256"]),
                        source_media_manifest_hash=source_manifest_hash,
                    )
                )
            store.model_manifest = build_embedding_model_manifest(
                backend_namespace=active_backend,
                model_path=config.model.adaface_model_path,
                embedding_dimension=int(profile["embedding_dim"]),
            )
            record = store.replace_samples(
                normalized_label,
                enrollment_samples,
                active_backend,
            )
            aggregate_source_hash = store.source_media_manifest_hash()
            if aggregate_source_hash:
                store.model_manifest["sourceMediaManifestHash"] = aggregate_source_hash
            identity = _identity_payload(
                record.label,
                list(record.embeddings),
                model_manifest=store.model_manifest,
                samples=record.samples,
            )
            if not _is_source_backed_identity(identity):
                raise RuntimeError(
                    "Candidate promotion failed the source-backed enrollment contract"
                )

            publication = {
                "embeddingBackend": active_backend,
                **identity,
                "workerToken": self.worker_token,
                "sessionCompletion": {"sessionId": session_id, "processingClaimId": claim_id},
            }
            record_source_confirmations(candidate_db_path, {
                "backend_id": backend_id, "source_session_id": session_id,
                "source_media_manifest_hash": source_manifest_hash, "reviewed_source_sha256s": reviewed_hashes,
            })
            try:
                self.client.mutation("identitySync:replaceForWorker", publication)
            except Exception:
                identities = self.client.query(
                    "identitySync:listForWorker",
                    {"embeddingBackend": active_backend, **worker_args(self.worker_token)},
                )
                if not any(item.get("label") == normalized_label and item.get("embeddingProvenance") == identity.get("embeddingProvenance") and item.get("embeddingKeys") == identity["embeddingKeys"] for item in identities):
                    raise
            published = True
            role_error: str | None = None
            if normalized_roles is not None:
                try:
                    self.client.mutation(
                        "identitySync:setRolesForWorker",
                        {
                            "embeddingBackend": active_backend,
                            "label": normalized_label,
                            "roles": normalized_roles,
                            "workerToken": self.worker_token,
                        },
                    )
                    store.set_roles(normalized_label, normalized_roles)
                except Exception as exc:
                    role_error = str(exc)
                    logger.warning(
                        "Candidate promotion %s published %s but role update failed: %s",
                        session_id,
                        normalized_label,
                        exc,
                    )
            try:
                with self.runtime.enrollment_lock:
                    self.runtime._save_enrollment_registry_locked()
                local_store_committed = True
            except Exception as exc:
                logger.warning(
                    "Candidate promotion %s completed in the cloud but local registry "
                    "commit failed; identity convergence will retry it: %s",
                    session_id,
                    exc,
                )

            first_face = cv2.imdecode(
                np.frombuffer(bytes(samples[0]["face_png"]), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if first_face is not None:
                try:
                    save_profile_image(
                        normalized_label,
                        first_face,
                        registry_path=self.runtime.registry_path,
                    )
                except Exception as exc:
                    logger.warning(
                        "Candidate promotion %s completed without profile thumbnail: %s",
                        normalized_label,
                        exc,
                    )
        except Exception as exc:
            if not published:
                try:
                    update_processing_status(
                        self.client,
                        session_id=session_id,
                        token=self.worker_token,
                        status="failed",
                        error=str(exc),
                        processing_claim_id=claim_id,
                    )
                except Exception:
                    logger.exception(
                        "Could not mark failed candidate promotion %s",
                        session_id,
                    )
            raise
        finally:
            if not local_store_committed:
                _discard_staged_enrollment_store(self.runtime)

        delete_options: dict[str, Any] = {}
        if confirmed_encounter_ids is not None:
            delete_options["confirmed_encounter_ids"] = confirmed_encounter_ids
        removed = delete_candidate_profile(candidate_db_path, encounter_id, **delete_options)
        response: dict[str, Any] = {
            "promoted": True,
            "label": normalized_label,
            "session_id": session_id,
            "source_faces": len(samples),
            "candidate_captures_removed": removed,
        }
        if normalized_roles is not None:
            if role_error is None:
                response["roles"] = normalized_roles
            else:
                response["role_error"] = role_error
        return response

    def delete_identity(self, embedding_backend: str, label: str) -> None:
        if not self.worker_token:
            raise RuntimeError("Cloud identity deletion requires MODEL_WORKER_TOKEN")
        self.client.mutation(
            "identitySync:deleteForWorker",
            {
                "embeddingBackend": embedding_backend,
                "label": label,
                "workerToken": self.worker_token,
            },
        )
        self.runtime.delete_active_enrollment(label, embedding_backend)

    def rename_identity(self, embedding_backend: str, old_label: str, new_label: str) -> None:
        if not self.worker_token:
            raise RuntimeError("Cloud identity rename requires MODEL_WORKER_TOKEN")
        with self.runtime.enrollment_lock:
            store = self.runtime.enrollment_registry.get_store(embedding_backend)
            record = next((item for item in store.records if item.label == old_label), None)
            if record is None:
                raise KeyError("Identity not found")
            identity = _identity_payload(
                record.label,
                list(record.embeddings),
                model_manifest=store.model_manifest,
                samples=record.samples,
            )
        self.client.mutation(
            "identitySync:mergeForWorker",
            {"embeddingBackend": embedding_backend, **identity, "workerToken": self.worker_token},
        )
        self.client.mutation(
            "identitySync:renameForWorker",
            {
                "embeddingBackend": embedding_backend,
                "oldLabel": old_label,
                "newLabel": new_label,
                "workerToken": self.worker_token,
            },
        )
        self.runtime.rename_active_enrollment(old_label, new_label, embedding_backend)

    def set_identity_enabled(self, embedding_backend: str, label: str, enabled: bool) -> None:
        if not self.worker_token:
            raise RuntimeError("Cloud identity state changes require MODEL_WORKER_TOKEN")
        self.client.mutation(
            "identitySync:setEnabledForWorker",
            {
                "embeddingBackend": embedding_backend,
                "label": label,
                "enabled": bool(enabled),
                "workerToken": self.worker_token,
            },
        )
        if not self.runtime.set_active_enrollment_enabled(label, bool(enabled), embedding_backend):
            raise KeyError("Identity not found")

    def set_identity_role(self, embedding_backend: str, label: str, role: str) -> None:
        if not self.worker_token:
            raise RuntimeError("Cloud identity role changes require MODEL_WORKER_TOKEN")
        normalized = normalize_identity_role(role)
        if normalized is None:
            raise ValueError("role is required")
        self.client.mutation(
            "identitySync:setRoleForWorker",
            {
                "embeddingBackend": embedding_backend,
                "label": label,
                "role": normalized,
                "workerToken": self.worker_token,
            },
        )
        if not self.runtime.set_active_enrollment_role(label, normalized, embedding_backend):
            raise KeyError("Identity not found")

    def set_identity_roles(self, embedding_backend: str, label: str, roles: list[str]) -> None:
        if not self.worker_token:
            raise RuntimeError("Cloud identity role changes require MODEL_WORKER_TOKEN")
        normalized = list(normalize_identity_roles(roles))
        self.client.mutation(
            "identitySync:setRolesForWorker",
            {
                "embeddingBackend": embedding_backend,
                "label": label,
                "roles": normalized,
                "workerToken": self.worker_token,
            },
        )
        if not self.runtime.set_active_enrollment_roles(label, normalized, embedding_backend):
            raise KeyError("Identity not found")

    def retry_session(self, session_id: str) -> None:
        self.client.mutation(
            "enrollment:retrySessionForWorker",
            {
                "sessionId": session_id,
                "force": True,
                **worker_args(self.worker_token),
            },
        )

    def _run(self) -> None:
        self.logger("[convex-enrollment] reactive sync worker started")
        try:
            self._recover_expired_claims()
            self._start_watchers()
            while not self._stop_event.is_set():
                with self._work_condition:
                    while (
                        self._pending_sessions is None
                        and self._pending_identity_snapshot is None
                        and not self._stop_event.is_set()
                    ):
                        self._work_condition.wait()
                    if self._stop_event.is_set():
                        break
                    sessions = self._pending_sessions
                    sessions_generation = self._sessions_generation
                    identity_snapshot = self._pending_identity_snapshot
                    self._pending_sessions = None
                    self._pending_identity_snapshot = None

                try:
                    processed = 0
                    deferred = False
                    if sessions:
                        session_result = self._process_subscribed_sessions(sessions)
                        if session_result is None:
                            deferred = True
                        else:
                            processed = session_result
                    synced = 0
                    if identity_snapshot is not None:
                        with self.runtime.inference_admission_lock:
                            synced = sync_enrollment_identities(
                                self.client,
                                self.runtime,
                                self.worker_token,
                                cloud_snapshot=identity_snapshot,
                            )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    with self._state_lock:
                        previous_error = self._last_error
                        self._consecutive_failures += 1
                        failures = self._consecutive_failures
                        retry_seconds = min(
                            self.max_backoff_seconds,
                            self.base_retry_seconds * (2 ** min(failures - 1, 10)),
                        )
                        self._last_error = error
                        self._last_result = "error"
                        self._last_processed_count = 0
                        self._retry_seconds = retry_seconds
                    if previous_error != error or failures == 1 or failures & (failures - 1) == 0:
                        self.logger(
                            f"[convex-enrollment] reactive work failed ({error}); retrying in "
                            f"{retry_seconds:g}s (failure {failures})"
                        )
                    self._stop_event.wait(retry_seconds)
                    with self._work_condition:
                        if sessions and self._sessions_generation == sessions_generation:
                            self._pending_sessions = sessions
                        if identity_snapshot is not None and self._pending_identity_snapshot is None:
                            self._pending_identity_snapshot = identity_snapshot
                        self._work_condition.notify_all()
                    continue

                with self._state_lock:
                    recovered_failures = self._consecutive_failures
                    self._last_error = None
                    self._consecutive_failures = 0
                    self._retry_seconds = self.base_retry_seconds
                    if self._last_result not in {"waiting_for_live_run", "waiting_for_memory"}:
                        self._last_result = "processed" if processed > 0 else "subscribed"
                    self._last_processed_count = processed
                    self._last_synced_identity_count = synced
                if recovered_failures:
                    self.logger(
                        f"[convex-enrollment] sync recovered after {recovered_failures} failure(s)"
                    )
                if deferred:
                    self._stop_event.wait(self.base_retry_seconds)
                    with self._work_condition:
                        if sessions and self._sessions_generation == sessions_generation:
                            self._pending_sessions = sessions
                            self._work_condition.notify_all()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            with self._state_lock:
                self._last_error = error
                self._last_result = "error"
            self.logger(f"[convex-enrollment] reactive sync stopped: {error}")
        finally:
            self._stop_event.set()
            self._join_watchers()
            with self._state_lock:
                self._running = False
