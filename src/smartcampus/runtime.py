from __future__ import annotations

from dataclasses import replace
from functools import wraps
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import threading
import tempfile
import time
from typing import Callable

import cv2
import numpy as np

from .backends import backend_id_for_name
from .benchmark import BenchmarkManager
from .config import AppConfig, CameraConfig, default_app_config, load_config, load_config_payload
from .guest_memory import GuestMemoryStore
from .identity import EnrollmentRegistry, EnrollmentSample, EnrollmentStore
from .jobs import JobManager
from .presets import get_model_preset, list_model_presets
from .profile_quality import (
    embedding_profiles_from_enrollment_records,
    embedding_profiles_from_guest_profiles,
    rate_enrollment_record,
    rate_guest_profile,
)
from .utils import cosine_similarity, l2_normalize
from .system_resources import system_memory_snapshot
from .logging_config import preload_onnxruntime


ROOT_DIR = Path(__file__).resolve().parents[2]
JOBS_DIR = ROOT_DIR / "data" / "jobs"
BENCHMARKS_DIR = ROOT_DIR / "data" / "benchmarks"
RUNTIME_DIR = ROOT_DIR / "data" / "runtime"
LEGACY_ACTIVE_ENROLLMENT_PATH = RUNTIME_DIR / "active_enrollment.json"
ENROLLMENT_REGISTRY_PATH = RUNTIME_DIR / "enrollment_registry.json"
GUEST_MEMORY_PATH = RUNTIME_DIR / "guest_memory.json"
PROFILE_QUALITY_CACHE_VERSION = 1
_WINDOWS_CAMERA_ENUM_SENTINEL = "SMARTCAMPUS_CAMERA_NAMES="


def _serialize_gpu_admission(method):
    """Prevent a new live GPU job from racing hosted enrollment setup/work."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self.inference_admission_lock:
            return method(self, *args, **kwargs)

    return wrapped


def _enrollment_rating_fingerprint(embedding_backend: str, record, records, config) -> str:
    digest = hashlib.sha256()
    digest.update(f"enrollment-rating-v{PROFILE_QUALITY_CACHE_VERSION}\0{embedding_backend}\0".encode("utf-8"))
    digest.update(repr(config).encode("utf-8"))
    for candidate in sorted(records, key=lambda item: item.label):
        digest.update(b"\0label\0")
        digest.update(candidate.label.encode("utf-8"))
        for embedding in candidate.embeddings:
            digest.update(np.asarray(embedding, dtype=np.float32).reshape(-1).tobytes())
        if candidate is record:
            for sample in candidate.samples or []:
                digest.update(
                    repr(
                        (
                            sample.quality_score, sample.usefulness, sample.liveness_status,
                            sample.liveness_score, sample.embedding_norm, sample.pose_bucket,
                            sample.face_size, sample.frame_index, sample.timestamp_ms,
                            sample.bucket, sample.diversity_score, sample.is_template,
                        )
                    ).encode("utf-8")
                )
    return digest.hexdigest()


def _guest_possible_enrollment_matches(profile, enrollment_records, config) -> list[dict]:
    if not profile.samples or not enrollment_records:
        return []
    guest_vectors = [l2_normalize(np.asarray(sample.embedding, dtype=np.float32)) for sample in profile.samples]
    guest_centroid = profile.centroid
    if guest_centroid is None:
        return []

    matches: list[dict] = []
    candidate_floor = max(0.0, min(config.assign_threshold, config.update_threshold) - 0.02)
    likely_floor = max(config.update_threshold, config.assign_threshold + 0.06)
    for record in enrollment_records:
        enrollment_vectors = [
            l2_normalize(np.asarray(embedding, dtype=np.float32))
            for embedding in record.embeddings
            if np.asarray(embedding).shape == guest_vectors[0].shape
        ]
        if not enrollment_vectors:
            continue

        pair_scores = [
            cosine_similarity(guest_vector, enrollment_vector)
            for guest_vector in guest_vectors
            for enrollment_vector in enrollment_vectors
        ]
        if not pair_scores:
            continue
        best_score = max(pair_scores)
        top_scores = sorted(pair_scores, reverse=True)[: min(3, len(pair_scores))]
        top_mean = float(np.mean(top_scores))
        enrollment_centroid = l2_normalize(np.mean(np.stack(enrollment_vectors), axis=0))
        centroid_score = cosine_similarity(guest_centroid, enrollment_centroid)
        evidence_score = (0.45 * best_score) + (0.35 * centroid_score) + (0.20 * top_mean)
        if evidence_score < candidate_floor and best_score < candidate_floor:
            continue

        useful_samples = sum(1 for sample in profile.samples if sample.usefulness >= config.min_sample_usefulness)
        status = "needs_more_evidence"
        if (
            evidence_score >= likely_floor
            and best_score >= likely_floor
            and useful_samples >= 2
            and len(profile.samples) >= 2
        ):
            status = "likely_same_person"
        elif evidence_score >= candidate_floor or best_score >= candidate_floor:
            status = "possible_same_person"

        needs: list[str] = []
        if len(profile.samples) < 3:
            needs.append("more_guest_samples_before_merge")
        if useful_samples < 2:
            needs.append("cleaner_guest_samples")
        if centroid_score < config.update_threshold:
            needs.append("better_cross_camera_consistency")
        if best_score < likely_floor:
            needs.append("stronger_match_evidence")

        matches.append(
            {
                "label": record.label,
                "status": status,
                "evidence_score": round(float(evidence_score), 4),
                "best_similarity": round(float(best_score), 4),
                "centroid_similarity": round(float(centroid_score), 4),
                "top_mean_similarity": round(float(top_mean), 4),
                "guest_sample_count": len(profile.samples),
                "useful_guest_sample_count": useful_samples,
                "enrollment_embedding_count": len(enrollment_vectors),
                "needs": needs,
                "action": "review_merge" if status == "likely_same_person" else "collect_more_evidence",
            }
        )
    return sorted(matches, key=lambda item: item["evidence_score"], reverse=True)[:3]


class SmartCampusRuntime:
    def __init__(
        self,
        *,
        jobs_dir: Path = JOBS_DIR,
        benchmarks_dir: Path = BENCHMARKS_DIR,
        runtime_dir: Path = RUNTIME_DIR,
        config_path: Path | None = ROOT_DIR / "config.json",
        enrollment_registry_path: Path = ENROLLMENT_REGISTRY_PATH,
        legacy_active_enrollment_path: Path = LEGACY_ACTIVE_ENROLLMENT_PATH,
        guest_memory_path: Path = GUEST_MEMORY_PATH,
        performance_activity_callback: Callable[[bool], None] | None = None,
    ) -> None:
        self.jobs_dir = jobs_dir
        self.benchmarks_dir = benchmarks_dir
        self.runtime_dir = runtime_dir
        self.config_path = None if config_path is None else Path(config_path)
        self.enrollment_registry_path = enrollment_registry_path
        self.legacy_active_enrollment_path = legacy_active_enrollment_path
        self.guest_memory_path = guest_memory_path
        self.profile_quality_cache_path = self.runtime_dir / "profile_quality_cache.json"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.enrollment_lock = threading.RLock()
        self.inference_admission_lock = threading.Lock()
        self.guest_memory_lock = threading.RLock()
        self.preview_lock = threading.RLock()
        self.profile_quality_cache_lock = threading.RLock()
        self._windows_camera_names: list[str] | None = None
        self.preview_sessions: dict[int, dict] = {}
        self.enrollment_registry = EnrollmentRegistry.load(
            self.enrollment_registry_path,
            legacy_path=self.legacy_active_enrollment_path
        )
        self._enrollment_registry_mtime = self._registry_mtime()
        self.guest_memory_store = GuestMemoryStore.load(
            self.guest_memory_path,
            config=default_app_config().guest_memory,
        )
        self._profile_quality_cache = self._load_profile_quality_cache()
        self.job_manager = JobManager(
            self.jobs_dir,
            performance_activity_callback=performance_activity_callback,
        )
        self.benchmark_manager = BenchmarkManager(self.benchmarks_dir, self.job_manager)

    def _load_profile_quality_cache(self) -> dict[str, dict]:
        try:
            payload = json.loads(self.profile_quality_cache_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return {}
        if payload.get("version") != PROFILE_QUALITY_CACHE_VERSION or not isinstance(payload.get("ratings"), dict):
            return {}
        return {str(key): value for key, value in payload["ratings"].items() if isinstance(value, dict)}

    def _save_profile_quality_cache(self) -> None:
        self._profile_quality_cache = dict(list(self._profile_quality_cache.items())[-512:])
        payload = {"version": PROFILE_QUALITY_CACHE_VERSION, "ratings": self._profile_quality_cache}
        temporary_path = self.profile_quality_cache_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary_path.replace(self.profile_quality_cache_path)

    def _cached_enrollment_rating(self, embedding_backend: str, record, records, config) -> tuple[dict, bool]:
        key = _enrollment_rating_fingerprint(embedding_backend, record, records, config)
        with self.profile_quality_cache_lock:
            cached = self._profile_quality_cache.get(key)
        if cached is not None:
            return cached, True
        comparisons = embedding_profiles_from_enrollment_records(records)
        payload = rate_enrollment_record(record, config=config, comparison_profiles=comparisons).to_payload()
        with self.profile_quality_cache_lock:
            self._profile_quality_cache[key] = payload
            try:
                self._save_profile_quality_cache()
            except OSError:
                # Ratings remain available in-memory if a deployment's runtime
                # directory becomes temporarily read-only.
                pass
        return payload, False

    @property
    def preview_capture(self) -> cv2.VideoCapture | None:
        if len(self.preview_sessions) != 1:
            return None
        return next(iter(self.preview_sessions.values())).get("capture")

    def shutdown(self) -> None:
        """Release previews and live jobs before the desktop process exits."""
        with self.preview_lock:
            self._release_preview_capture_locked()
        self.job_manager.shutdown()

    @property
    def preview_camera_index(self) -> int | None:
        if len(self.preview_sessions) != 1:
            return None
        return next(iter(self.preview_sessions.keys()))

    @property
    def preview_camera_config(self) -> CameraConfig | None:
        if len(self.preview_sessions) != 1:
            return None
        return next(iter(self.preview_sessions.values())).get("config")

    @property
    def preview_capture_report(self) -> dict | None:
        if len(self.preview_sessions) != 1:
            return None
        return next(iter(self.preview_sessions.values())).get("report")

    def _windows_camera_name_hints(self) -> list[str]:
        if sys.platform != "win32":
            return []
        if self._windows_camera_names is not None:
            return list(self._windows_camera_names)
        # Some virtual-camera DirectShow filters write hundreds of native log
        # lines while devices are enumerated. Run enumeration in a short-lived
        # child so those driver messages are captured and their COM state cannot
        # pollute the long-running desktop process. The returned order remains
        # DirectShow's order, which is also the order used to open named cameras.
        enumerate_script = (
            "import json\n"
            "from pygrabber.dshow_graph import FilterGraph\n"
            "names = [str(item).strip() for item in FilterGraph().get_input_devices() if str(item).strip()]\n"
            f"print({_WINDOWS_CAMERA_ENUM_SENTINEL!r} + json.dumps(names))\n"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", enumerate_script],
                capture_output=True,
                text=True,
                check=False,
                timeout=8,
            )
            directshow_payload = next(
                (
                    line[len(_WINDOWS_CAMERA_ENUM_SENTINEL):]
                    for line in reversed(result.stdout.splitlines())
                    if line.startswith(_WINDOWS_CAMERA_ENUM_SENTINEL)
                ),
                None,
            )
            if result.returncode == 0 and directshow_payload is not None:
                parsed = json.loads(directshow_payload)
                names = [str(item).strip() for item in parsed if str(item).strip()]
                if names:
                    self._windows_camera_names = names
                    return list(names)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, TypeError):
            pass

        command = (
            "Get-CimInstance Win32_PnPEntity | "
            "Where-Object { $_.PNPClass -eq 'Camera' -or $_.Service -eq 'usbvideo' } | "
            "Select-Object -ExpandProperty Name | ConvertTo-Json -Depth 2"
        )
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                check=False,
                timeout=5
            )
        except Exception:
            return []
        if result.returncode != 0 or not result.stdout.strip():
            return []
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            return []
        if isinstance(payload, str):
            names = [payload]
        elif isinstance(payload, list):
            names = [str(item) for item in payload if isinstance(item, str)]
        else:
            names = []
        filtered: list[str] = []
        seen: set[str] = set()
        for name in names:
            cleaned = name.strip()
            if not cleaned or cleaned in seen:
                continue
            filtered.append(cleaned)
            seen.add(cleaned)
        self._windows_camera_names = filtered
        return list(filtered)

    def refresh_camera_devices(self) -> None:
        """Invalidate cached Windows enumeration before an explicit refresh.

        DirectShow enumeration can initialize verbose third-party virtual-camera
        drivers. Cache the result during normal preview/control operations and
        only repeat it when the operator asks for a device refresh.
        """
        self._windows_camera_names = None

    def _linux_camera_name_hint_for_index(self, camera_index: int) -> str | None:
        if sys.platform == "win32":
            return None
        name_path = Path(f"/sys/class/video4linux/video{camera_index}/name")
        try:
            name = name_path.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return name or None

    def _linux_video_node_is_primary_capture(self, camera_index: int) -> bool:
        if sys.platform == "win32":
            return True
        index_path = Path(f"/sys/class/video4linux/video{camera_index}/index")
        try:
            node_index = int(index_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return not sys.platform.startswith("linux")
        return node_index == 0

    def _probe_camera_capture(self, camera_index: int) -> tuple[cv2.VideoCapture | None, dict | None]:
        from .pipeline import open_video_capture

        # Use the same format-negotiation logic as the pipeline (MJPEG first,
        # then resolution fallback ladder) so the preview matches what a live
        # run will actually receive.
        cfg = self._resolved_camera_config_for_index(camera_index)
        capture, negotiation = open_video_capture(camera_index, cfg)
        if not capture.isOpened():
            capture.release()
            return None, None
        for _ in range(4):
            ok, frame = capture.read()
            if ok and frame is not None and frame.size > 0:
                if negotiation is not None:
                    negotiation.delivered_width = int(frame.shape[1])
                    negotiation.delivered_height = int(frame.shape[0])
                return capture, self._capture_report_payload(negotiation)
        capture.release()
        return None, None

    def _load_probe_camera_config(self) -> CameraConfig:
        if self.config_path is not None and self.config_path.exists():
            try:
                return load_config(self.config_path).camera
            except Exception:
                pass
        return default_app_config().camera

    def _camera_name_hint_for_index(self, camera_index: int) -> str | None:
        name_hints = self._windows_camera_name_hints()
        if 0 <= camera_index < len(name_hints):
            return name_hints[camera_index]
        return self._linux_camera_name_hint_for_index(camera_index)

    def _resolved_camera_config_for_index(self, camera_index: int) -> CameraConfig:
        return self._resolve_camera_config_for_name(
            self._load_probe_camera_config(),
            self._camera_name_hint_for_index(camera_index),
        )

    def _resolved_camera_config_for_payload(self, camera_index: int, config: AppConfig) -> CameraConfig:
        return self._resolve_camera_config_for_name(config.camera, self._camera_name_hint_for_index(camera_index))

    def _resolve_camera_config_for_name(self, camera_cfg: CameraConfig, name_hint: str | None) -> CameraConfig:
        resolved = camera_cfg.resolved_for_device(name_hint)
        if sys.platform == "win32" and name_hint and resolved.profile_id == "default":
            # Windows device names come from DirectShow enumeration. MSMF can
            # use a different numeric order, so a named default camera must use
            # DirectShow too or the UI label can point at the wrong device.
            return replace(resolved, preferred_backend_order=("DSHOW",))
        return resolved

    def _capture_report_payload(self, negotiation) -> dict | None:
        if negotiation is None:
            return None
        return {
            "profile_id": negotiation.profile_id,
            "requested_backend": negotiation.requested_backend,
            "requested_fourcc": negotiation.requested_fourcc,
            "requested_width": negotiation.requested_width,
            "requested_height": negotiation.requested_height,
            "requested_fps": None if negotiation.requested_fps is None else round(float(negotiation.requested_fps), 2),
            "backend": negotiation.delivered_backend,
            "fourcc": negotiation.delivered_fourcc,
            "width": negotiation.delivered_width,
            "height": negotiation.delivered_height,
            "fps": None if negotiation.delivered_fps is None else round(float(negotiation.delivered_fps), 2),
        }

    def _release_preview_capture_locked(self, camera_index: int | None = None) -> None:
        if camera_index is None:
            indices = list(self.preview_sessions.keys())
        else:
            indices = [camera_index]
        for index in indices:
            session = self.preview_sessions.pop(index, None)
            if not session:
                continue
            capture = session.get("capture")
            if capture is not None:
                capture.release()
            controller = session.get("exposure_controller")
            if controller is not None:
                self.job_manager._unregister_adaptive_exposure_controller(index, controller)
                controller.close()

    def app_config_from_payload(self, payload: dict) -> AppConfig:
        base_dir = None if self.config_path is None else self.config_path.expanduser().resolve().parent
        return load_config_payload(payload, base_dir=base_dir)

    def preset_payload_for_id(self, preset_id: str) -> dict | None:
        preset = get_model_preset(preset_id)
        if preset is None:
            return None
        return {
            "id": preset.id,
            "label": preset.label,
            "description": preset.description,
            "config": preset.config
        }

    def backend_store_for_id(self, embedding_backend: str) -> EnrollmentStore:
        with self.enrollment_lock:
            self._reload_enrollment_registry_if_changed_locked()
            return self.enrollment_registry.get_store(embedding_backend)

    def _registry_mtime(self) -> int | None:
        try:
            return self.enrollment_registry_path.stat().st_mtime_ns
        except OSError:
            return None

    def _reload_enrollment_registry_if_changed_locked(self) -> None:
        current_mtime = self._registry_mtime()
        if current_mtime == self._enrollment_registry_mtime:
            return
        loaded_registry = EnrollmentRegistry.load(
            self.enrollment_registry_path,
            legacy_path=self.legacy_active_enrollment_path,
        )
        self.enrollment_registry.reconcile_from(loaded_registry)
        self._enrollment_registry_mtime = current_mtime

    def reload_enrollment_registry_if_changed(self) -> bool:
        """Reconcile registry edits made by another local process in place."""
        with self.enrollment_lock:
            previous_mtime = self._enrollment_registry_mtime
            self._reload_enrollment_registry_if_changed_locked()
            return self._enrollment_registry_mtime != previous_mtime

    def _save_enrollment_registry_locked(self) -> None:
        self.enrollment_registry.save(self.enrollment_registry_path)
        self._enrollment_registry_mtime = self._registry_mtime()

    def save_enrollment_registry(self) -> None:
        with self.enrollment_lock:
            self._save_enrollment_registry_locked()

    def store_for_config(self, config: AppConfig) -> EnrollmentStore:
        return self.backend_store_for_id(backend_id_for_name(config.model.face_backend))

    def enrollment_response(self, store: EnrollmentStore) -> dict:
        summaries = store.summaries()
        return {
            "loaded": True,
            "identities": summaries,
            "count": len(summaries),
            "embedding_backend": store.embedding_backend
        }

    def ensure_enrollment_backend_compatible(self, config: AppConfig, store: EnrollmentStore | None) -> None:
        if store is None:
            return
        selected_backend = backend_id_for_name(config.model.face_backend)
        if store.embedding_backend is None or store.is_compatible_with(selected_backend):
            return
        raise ValueError(
            f"Enrollment embeddings use backend '{store.embedding_backend}', but the selected preset uses '{selected_backend}'."
        )

    def guest_memory_for_config(self, config: AppConfig) -> GuestMemoryStore | None:
        if not config.guest_memory.enabled:
            return None
        with self.guest_memory_lock:
            self.guest_memory_store.config = config.guest_memory
            self.guest_memory_store.autosave_path = self.guest_memory_path
            return self.guest_memory_store

    def load_upload_store(
        self,
        payload: bytes | None,
        *,
        filename: str = "upload.json",
        fallback_backend: str | None = None
    ) -> EnrollmentStore | None:
        if payload is None:
            return None
        with tempfile.NamedTemporaryFile("wb", suffix=Path(filename).suffix or ".json", delete=False) as tmp_file:
            tmp_file_path = Path(tmp_file.name)
            tmp_file.write(payload)

        try:
            store = EnrollmentStore.load(tmp_file_path)
        finally:
            tmp_file_path.unlink(missing_ok=True)

        if fallback_backend is not None:
            store.ensure_backend(fallback_backend)
        return store

    def import_enrollment_file(self, path: str | Path, fallback_backend: str | None = None) -> dict:
        store = EnrollmentStore.load(path)
        return self.set_active_enrollment_store(store, fallback_backend=fallback_backend)

    def set_active_enrollment_store(
        self,
        store: EnrollmentStore,
        *,
        fallback_backend: str | None = None
    ) -> dict:
        resolved_backend = store.embedding_backend or fallback_backend
        if resolved_backend is None:
            raise ValueError("Enrollment file is missing embedding backend metadata")
        with self.enrollment_lock:
            resolved_store = self.enrollment_registry.replace_store(store, fallback_backend=resolved_backend)
            self._save_enrollment_registry_locked()
        return self.enrollment_response(resolved_store)

    def export_enrollment_store(self, embedding_backend: str, path: str | Path) -> Path:
        store = self.backend_store_for_id(embedding_backend)
        target = Path(path)
        store.save(target)
        return target

    def get_active_enrollment(self, embedding_backend: str) -> dict:
        return self.enrollment_response(self.backend_store_for_id(embedding_backend))

    def get_identity_profiles(self, embedding_backend: str) -> dict:
        with self.enrollment_lock:
            self._reload_enrollment_registry_if_changed_locked()
            enrollment_store = self.enrollment_registry.get_store(embedding_backend)
            enrollment_records = list(enrollment_store.records)
        with self.guest_memory_lock:
            if self.guest_memory_store.config.enabled:
                guest_profiles = [profile for profile in self.guest_memory_store.profiles if not profile.is_resolved]
            else:
                guest_profiles = []
            guest_config = self.guest_memory_store.config

        guest_comparisons = (
            embedding_profiles_from_enrollment_records(enrollment_records)
            + embedding_profiles_from_guest_profiles(guest_profiles)
        )
        profiles: list[dict] = []
        for record in enrollment_records:
            payload, rating_cached = self._cached_enrollment_rating(
                embedding_backend, record, enrollment_records, guest_config
            )
            captured_count = sum(1 for sample in (record.samples or []) if not sample.is_template)
            template_count = sum(1 for sample in (record.samples or []) if sample.is_template)
            profiles.append(
                {
                    "kind": "enrollment",
                    "id": record.label,
                    "label": record.label,
                    "embedding_count": len(record.embeddings),
                    "captured_embedding_count": captured_count,
                    "template_embedding_count": template_count,
                    "sample_count": captured_count,
                    "metadata": "samples" if record.samples else "embeddings_only",
                    "rating": payload,
                    "rating_cached": rating_cached,
                }
            )
        for profile in guest_profiles:
            report = rate_guest_profile(profile, config=guest_config, comparison_profiles=guest_comparisons)
            payload = report.to_payload()
            profiles.append(
                {
                    "kind": "guest",
                    "id": profile.guest_id,
                    "label": profile.label,
                    "embedding_count": len(profile.samples),
                    "sample_count": len(profile.samples),
                    "metadata": "samples",
                    "rating": payload,
                    "possible_matches": _guest_possible_enrollment_matches(profile, enrollment_records, guest_config),
                }
            )
        return {
            "embedding_backend": embedding_backend,
            "profiles": profiles,
            "count": len(profiles),
        }

    def clear_active_enrollment(self, embedding_backend: str) -> dict:
        with self.enrollment_lock:
            store = self.enrollment_registry.clear_store(embedding_backend)
            self._save_enrollment_registry_locked()
        return self.enrollment_response(store)

    def rename_active_enrollment(self, old_label: str, new_label: str, embedding_backend: str) -> dict:
        with self.enrollment_lock:
            store = self.enrollment_registry.get_store(embedding_backend)
            if not store.rename(old_label, new_label):
                raise KeyError("Identity not found")
            self._save_enrollment_registry_locked()
        return self.enrollment_response(store)

    def delete_active_enrollment(self, label: str, embedding_backend: str) -> dict:
        with self.enrollment_lock:
            store = self.enrollment_registry.get_store(embedding_backend)
            if not store.delete(label):
                raise KeyError("Identity not found")
            self._save_enrollment_registry_locked()
        return self.enrollment_response(store)

    def rename_guest_profile(self, guest_id: str, display_name: str) -> dict:
        with self.guest_memory_lock:
            if not self.guest_memory_store.rename(guest_id, display_name):
                raise KeyError("Guest profile not found")
            self.guest_memory_store.save(self.guest_memory_path)
        return {"ok": True}

    def delete_guest_profile(self, guest_id: str) -> dict:
        with self.guest_memory_lock:
            if not self.guest_memory_store.delete(guest_id):
                raise KeyError("Guest profile not found")
            self.guest_memory_store.save(self.guest_memory_path)
        return {"ok": True}

    def get_model_presets(self) -> dict:
        return {"presets": list_model_presets()}

    @_serialize_gpu_admission
    def create_video_job(
        self,
        video_path: str | Path,
        config_payload: dict,
        enrollment_store: EnrollmentStore | None = None
    ) -> dict:
        config = self.app_config_from_payload(config_payload)
        active_store = self.store_for_config(config)
        resolved_store = enrollment_store or active_store
        self.ensure_enrollment_backend_compatible(config, resolved_store)
        guest_memory_store = self.guest_memory_for_config(config)
        record = self.job_manager.create_video_job(
            video_path=Path(video_path),
            config=config,
            config_payload=config_payload,
            enrollment_store=resolved_store,
            guest_memory_store=guest_memory_store,
        )
        return {"job_id": record.job_id, "status": record.status}

    @_serialize_gpu_admission
    def create_camera_job(
        self,
        camera_index: int,
        config_payload: dict,
        enrollment_store: EnrollmentStore | None = None
    ) -> dict:
        config_payload = json.loads(json.dumps(config_payload))
        config_payload = {
            **config_payload,
            "doorway": {
                **dict(config_payload.get("doorway") or {}),
                "passage_direction": "entry",
            },
        }
        config = self.app_config_from_payload(config_payload)
        resolved_camera_config = self._resolved_camera_config_for_payload(camera_index, config)
        if resolved_camera_config != config.camera:
            config = replace(config, camera=resolved_camera_config)
            config_payload = {
                **config_payload,
                "camera": {
                    **dict(config_payload.get("camera") or {}),
                    "profile_id": resolved_camera_config.profile_id,
                    "preferred_backend_order": list(resolved_camera_config.active_profile().preferred_backend_order),
                },
            }
        active_store = self.store_for_config(config)
        resolved_store = enrollment_store or active_store
        self.ensure_enrollment_backend_compatible(config, resolved_store)
        guest_memory_store = self.guest_memory_for_config(config)
        record = self.job_manager.create_camera_job(
            camera_index=camera_index,
            config=config,
            config_payload=config_payload,
            enrollment_store=resolved_store,
            guest_memory_store=guest_memory_store,
        )
        return {"job_id": record.job_id, "status": record.status}

    @_serialize_gpu_admission
    def create_camera_job_pair(
        self,
        camera_indices: dict[str, int],
        config_payload: dict,
        enrollment_store: EnrollmentStore | None = None,
        *,
        render_overlays: bool = True,
    ) -> dict:
        resolved_configs: dict[str, AppConfig] = {}
        resolved_payloads: dict[str, dict] = {}
        resolved_stores: dict[str, EnrollmentStore] = {}
        shared_camera_source = len(set(camera_indices.values())) < len(camera_indices)

        for slot_id, camera_index in camera_indices.items():
            config = self.app_config_from_payload(config_payload)
            resolved_camera_config = self._resolved_camera_config_for_payload(camera_index, config)
            slot_payload = json.loads(json.dumps(config_payload))
            profile_role = resolved_camera_config.active_profile().doorway_role
            camera_role = (
                profile_role
                if profile_role in {"outside_cam", "inside_cam"} and not shared_camera_source
                else "outside_cam" if slot_id == "A" else "inside_cam"
            )
            lane_direction = "entry" if camera_role == "outside_cam" else "exit"
            slot_payload["doorway"] = {
                **dict(slot_payload.get("doorway") or {}),
                "passage_direction": lane_direction,
            }
            slot_payload["camera"] = {
                **dict(slot_payload.get("camera") or {}),
                "camera_role": camera_role,
            }
            config = replace(config, doorway=replace(config.doorway, passage_direction=lane_direction))
            config = replace(config, camera=replace(config.camera, camera_role=camera_role))
            if resolved_camera_config != config.camera:
                resolved_camera_config = replace(resolved_camera_config, camera_role=camera_role)
                config = replace(config, camera=resolved_camera_config)
                slot_payload["camera"] = {
                    **dict(slot_payload.get("camera") or {}),
                    "profile_id": resolved_camera_config.profile_id,
                    "preferred_backend_order": list(resolved_camera_config.active_profile().preferred_backend_order),
                }
            active_store = self.store_for_config(config)
            resolved_store = enrollment_store or active_store
            self.ensure_enrollment_backend_compatible(config, resolved_store)
            resolved_configs[slot_id] = config
            resolved_payloads[slot_id] = slot_payload
            resolved_stores[slot_id] = resolved_store

        guest_memory_store = self.guest_memory_for_config(next(iter(resolved_configs.values()))) if resolved_configs else None
        records = self.job_manager.create_camera_job_pair(
            camera_indices=camera_indices,
            configs=resolved_configs,
            config_payloads=resolved_payloads,
            enrollment_stores=resolved_stores,
            guest_memory_store=guest_memory_store,
            render_overlays=render_overlays,
        )
        return {
            "jobs": {
                slot_id: {"job_id": record.job_id, "status": record.status}
                for slot_id, record in records.items()
            }
        }

    @_serialize_gpu_admission
    def create_preview_stream_job(
        self,
        config_payload: dict,
        *,
        source_name: str = "browser preview",
        enrollment_store: EnrollmentStore | None = None
    ) -> dict:
        config = self.app_config_from_payload(config_payload)
        active_store = self.store_for_config(config)
        resolved_store = enrollment_store or active_store
        self.ensure_enrollment_backend_compatible(config, resolved_store)
        guest_memory_store = self.guest_memory_for_config(config)
        record = self.job_manager.create_preview_stream_job(
            source_name=source_name,
            config=config,
            config_payload=config_payload,
            enrollment_store=resolved_store,
            guest_memory_store=guest_memory_store,
        )
        return {"job_id": record.job_id, "status": record.status}

    def get_job_record(self, job_id: str):
        record = self.job_manager.get(job_id)
        if record is None:
            raise KeyError("Job not found")
        return record

    def has_active_inference_jobs(self) -> bool:
        return self.job_manager.has_active_inference_jobs()

    def active_face_embedder(self):
        """Expose the live job's lock-protected face stack for enrollment."""
        return self.job_manager.active_face_embedder()

    def get_job(self, job_id: str) -> dict:
        record = self.get_job_record(job_id)
        return {
            "job_id": record.job_id,
            "status": record.status,
            "error": record.error,
            "input_video_name": record.input_source_name,
            "frame_count": record.frame_count,
            "events": self.job_manager.read_events(record),
            "reconciled_entry_events": list(record.latest_reconciled_entry_events),
            "entry_shadow_confirmation": record.latest_entry_shadow_confirmation,
            "passage_decision": record.latest_passage_decision,
            "confirmed_inside_labels": list(record.confirmed_inside_labels),
            "analysis": self.job_manager.get_analysis(record),
            "output_video_url": f"/api/jobs/{job_id}/video" if record.output_video_name else None,
            "frame_url": f"/api/jobs/{job_id}/frame" if self.job_manager.has_latest_frame(record) else None,
            "frame_history_url": f"/api/jobs/{job_id}/frames",
            "tracks": self.job_manager.get_tracks(record),
            "config": record.config,
            "source_kind": record.source_kind,
            "metrics": self.job_manager.get_metrics(record)
        }

    def get_live_job_snapshot(self, job_id: str) -> dict:
        """Return the bounded live state needed by detached display clients.

        Unlike ``get_job``, this does not reread event logs or rebuild completed
        analysis. The standalone engine polls it frequently for status/preview
        publication, so those disk-backed fields do not belong on this path.
        """
        record = self.get_job_record(job_id)
        return {
            "job_id": record.job_id,
            "status": record.status,
            "error": record.error,
            "frame_count": record.frame_count,
            "reconciled_entry_events": list(record.latest_reconciled_entry_events),
            "entry_shadow_confirmation": record.latest_entry_shadow_confirmation,
            "passage_decision": record.latest_passage_decision,
            "confirmed_inside_labels": list(record.confirmed_inside_labels),
            "tracks": self.job_manager.get_tracks(record),
            "metrics": self.job_manager.get_metrics(record),
        }

    def get_job_tracks(self, job_id: str) -> dict:
        record = self.get_job_record(job_id)
        return {"tracks": self.job_manager.get_tracks(record)}

    def stop_job(self, job_id: str) -> dict:
        record = self.job_manager.stop(job_id)
        if record is None:
            raise KeyError("Job not found")
        return {"job_id": record.job_id, "status": "stopping"}

    def push_preview_frame(self, job_id: str, frame: np.ndarray, timestamp_ms: float) -> dict:
        record = self.get_job_record(job_id)
        if record.preview_frame_queue is None:
            raise ValueError("Job is not accepting preview-stream frames")
        self.job_manager.push_preview_frame(record, frame, timestamp_ms)
        return {"ok": True}

    def get_latest_frame_bytes(self, job_id: str) -> bytes:
        record = self.get_job_record(job_id)
        payload = self.job_manager.get_latest_frame(record)
        if payload is None:
            raise KeyError("Frame not ready")
        return payload

    def get_latest_stage_frame(self, job_id: str) -> dict[str, object]:
        record = self.get_job_record(job_id)
        payload = self.job_manager.get_latest_stage_frame(record)
        if payload is None:
            raise KeyError("Frame not ready")
        return payload

    def get_frame_history(self, job_id: str, start: int = 0, limit: int = 1000) -> dict:
        record = self.get_job_record(job_id)
        frames = self.job_manager.get_frame_history(record, start=start, limit=limit)
        return {
            "frames": frames,
            "start": start,
            "limit": limit,
            "frame_count": record.frame_count,
            "has_more": len(frames) >= limit
        }

    def get_output_video_path(self, job_id: str) -> Path:
        record = self.get_job_record(job_id)
        if record.output_video_name is None:
            raise KeyError("Output video not ready")
        video_path = record.job_dir / "output" / record.output_video_name
        if not video_path.exists():
            raise KeyError("Output video missing")
        return video_path

    def get_job_frame_image_bytes(self, job_id: str, frame_index: int) -> bytes:
        video_path = self.get_output_video_path(job_id)
        capture = cv2.VideoCapture(str(video_path))
        try:
            if not capture.isOpened():
                raise RuntimeError("Unable to open output video")
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise KeyError("Frame not found in output video")
            encoded_ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not encoded_ok:
                raise RuntimeError("Unable to encode output frame")
            return encoded.tobytes()
        finally:
            capture.release()

    def get_track_enrollment_session(self, job_id: str, track_id: int) -> dict:
        record = self.get_job_record(job_id)
        session = self.job_manager.get_enrollment_session(record, track_id)
        if session is None:
            raise KeyError("Enrollment session not found")
        return {"session": session}

    def start_track_enrollment_session(self, job_id: str, track_id: int, label: str) -> dict:
        record = self.get_job_record(job_id)
        snapshot = self.job_manager.get_track_snapshot(record, track_id)
        if snapshot is None:
            raise KeyError("Track not found")
        configured_backend = backend_id_for_name(record.config.get("model", {}).get("face_backend", "insightface"))
        embedding_backend = snapshot.embedding_backend or configured_backend
        session = self.job_manager.start_enrollment_session(
            record,
            track_id=track_id,
            label=label,
            embedding_backend=embedding_backend
        )
        return {"ok": True, "session": session}

    def cancel_track_enrollment_session(self, job_id: str, track_id: int) -> dict:
        record = self.get_job_record(job_id)
        session = self.job_manager.cancel_enrollment_session(record, track_id)
        return {"ok": True, "session": session}

    def commit_track_enrollment_session(self, job_id: str, track_id: int) -> dict:
        record = self.get_job_record(job_id)
        session = self.job_manager.get_enrollment_session(record, track_id)
        if session is None:
            raise KeyError("Enrollment session not found")
        store = self.backend_store_for_id(session["embedding_backend"])
        with self.enrollment_lock:
            committed_session = self.job_manager.commit_enrollment_session(record, track_id, store)
            self._save_enrollment_registry_locked()
            summaries = store.summaries()
        return {
            "ok": True,
            "session": committed_session,
            "identities": summaries,
            "count": len(summaries),
            "registered_label": committed_session["label"],
            "saved_embeddings": committed_session["saved_embedding_count"],
            "embedding_backend": store.embedding_backend
        }

    def register_track_identity(self, job_id: str, track_id: int, label: str) -> dict:
        record = self.get_job_record(job_id)
        snapshot = self.job_manager.get_track_snapshot(record, track_id)
        if snapshot is None:
            raise KeyError("Track not found")
        if snapshot.embedding is None:
            raise ValueError("Track has no face embedding to register")
        if snapshot.embedding_backend is None:
            raise ValueError("Track has no face backend metadata")
        config = self.app_config_from_payload(record.config)
        store = self.store_for_config(config)
        with self.enrollment_lock:
            store.upsert_samples(
                label,
                [
                    EnrollmentSample(
                        embedding=np.asarray(snapshot.embedding, dtype=np.float32),
                        quality_score=snapshot.face_quality_score,
                        usefulness=snapshot.face_quality_score,
                        liveness_status=snapshot.liveness_status,
                        liveness_score=snapshot.liveness_score,
                        embedding_norm=snapshot.embedding_norm,
                        pose_bucket=snapshot.pose_bucket,
                        face_size=snapshot.pose_face_size,
                        frame_index=snapshot.frame_index,
                        timestamp_ms=snapshot.timestamp_ms,
                        source_track_id=snapshot.track_id,
                        bucket=snapshot.pose_bucket,
                        face_confidence=snapshot.face_confidence,
                        blur_score=snapshot.face_blur_score,
                        brightness_score=snapshot.face_brightness_score,
                    )
                ],
                snapshot.embedding_backend,
            )
            self._save_enrollment_registry_locked()
            summaries = store.summaries()
            embedding_backend = store.embedding_backend
        return {
            "ok": True,
            "identities": summaries,
            "count": len(summaries),
            "registered_label": label,
            "embedding_backend": embedding_backend
        }

    def runtime_info(self) -> dict:
        info = {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch_cuda_available": False,
            "torch_cuda_device": None,
            "torch_version_cuda": None,
            "onnxruntime_version": None,
            "onnxruntime_providers": [],
        }
        try:
            import torch

            info["torch_cuda_available"] = bool(torch.cuda.is_available())
            info["torch_version_cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                info["torch_cuda_device"] = torch.cuda.get_device_name(0)
        except Exception as exc:  # pragma: no cover - runtime only
            info["torch_error"] = str(exc)
        try:
            ort = preload_onnxruntime()

            info["onnxruntime_version"] = ort.__version__
            info["onnxruntime_providers"] = ort.get_available_providers()
        except Exception as exc:  # pragma: no cover - runtime only
            info["onnxruntime_error"] = str(exc)
        return info

    def system_resources(self) -> dict:
        return system_memory_snapshot()

    def runtime_cameras(self, max_index: int = 4) -> dict:
        from .camera_controls import linux_camera_usb_speed_mbps

        limit = max(1, min(8, int(max_index)))
        name_hints = self._windows_camera_name_hints()
        if name_hints:
            camera_cfg = self._load_probe_camera_config()
            cameras = []
            for index, name in enumerate(name_hints[:limit]):
                resolved = camera_cfg.resolved_for_device(name)
                cameras.append({
                    "index": index,
                    "name": name,
                    "system_name_hint": name,
                    "width": None,
                    "height": None,
                    "fps": None,
                    "backend": None,
                    "fourcc": None,
                    "requested_width": None,
                    "requested_height": None,
                    "requested_fps": None,
                    "requested_backend": None,
                    "requested_fourcc": None,
                    "profile_id": resolved.profile_id,
                    "doorway_role": resolved.camera_role or resolved.active_profile().doorway_role,
                })
            return {"cameras": cameras}

        cameras: list[dict] = []
        camera_cfg = self._load_probe_camera_config()
        for index in range(limit):
            if not self._linux_video_node_is_primary_capture(index):
                continue
            capture, capture_report = self._probe_camera_capture(index)
            if capture is None:
                continue

            ok, frame = capture.read()
            capture.release()

            if not ok or frame is None or frame.size == 0:
                continue

            system_name_hint = self._camera_name_hint_for_index(index)
            name = system_name_hint or f"Camera {index}"
            resolved_camera = camera_cfg.resolved_for_device(system_name_hint)
            width = int(frame.shape[1])
            height = int(frame.shape[0])
            fps = None if capture_report is None else capture_report.get("fps")
            cameras.append(
                {
                    "index": index,
                    "name": name,
                    "system_name_hint": system_name_hint,
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "backend": None if capture_report is None else capture_report.get("backend"),
                    "fourcc": None if capture_report is None else capture_report.get("fourcc"),
                    "requested_width": None if capture_report is None else capture_report.get("requested_width"),
                    "requested_height": None if capture_report is None else capture_report.get("requested_height"),
                    "requested_fps": None if capture_report is None else capture_report.get("requested_fps"),
                    "requested_backend": None if capture_report is None else capture_report.get("requested_backend"),
                    "requested_fourcc": None if capture_report is None else capture_report.get("requested_fourcc"),
                    "profile_id": None if capture_report is None else capture_report.get("profile_id"),
                    "doorway_role": resolved_camera.camera_role or resolved_camera.active_profile().doorway_role,
                    "usb_speed_mbps": linux_camera_usb_speed_mbps(index),
                }
            )
        return {"cameras": cameras}

    def camera_controls(self, camera_index: int) -> dict:
        from .camera_controls import list_camera_controls

        camera_cfg = self._resolved_camera_config_for_index(camera_index)
        flip_vertical, flip_horizontal = self.job_manager.camera_orientation(camera_index, camera_cfg)
        denoise_enabled = self.job_manager.camera_denoiser_enabled(camera_index, camera_cfg)
        controls = list_camera_controls(camera_index)
        active_profile = camera_cfg.active_profile()
        # A reset means the matched deployment profile, not the driver's
        # factory value and not a fuzzy match against config.example.json.
        for ctrl in controls:
            ctrl_name = ctrl.get("name")
            if ctrl_name in active_profile.uvc_controls:
                ctrl["default"] = active_profile.uvc_controls[ctrl_name]

        controls.extend(
            [
                {
                    "name": "low_light_denoise_enabled",
                    "label": "Low-Light Detector Denoise",
                    "type": "bool",
                    "value": int(denoise_enabled),
                    "default": int(active_profile.low_light_denoise_enabled),
                    "minimum": 0,
                    "maximum": 1,
                    "step": 1,
                    "options": [],
                    "flags": [],
                    "inactive": False,
                    "read_only": False,
                    "source": "software",
                },
                {
                    "name": "flip_vertical",
                    "label": "Flip Vertical",
                    "type": "bool",
                    "value": int(flip_vertical),
                    "default": int(active_profile.flip_vertical),
                    "minimum": 0,
                    "maximum": 1,
                    "step": 1,
                    "options": [],
                    "flags": [],
                    "inactive": False,
                    "read_only": False,
                    "source": "software",
                },
                {
                    "name": "flip_horizontal",
                    "label": "Flip Horizontal",
                    "type": "bool",
                    "value": int(flip_horizontal),
                    "default": int(active_profile.flip_horizontal),
                    "minimum": 0,
                    "maximum": 1,
                    "step": 1,
                    "options": [],
                    "flags": [],
                    "inactive": False,
                    "read_only": False,
                    "source": "software",
                },
            ]
        )
        if active_profile.adaptive_exposure.available:
            auto_exp_ctrl = next((c for c in controls if c.get("name") == "auto_exposure"), None)
            auto_exp_val = auto_exp_ctrl.get("value") if auto_exp_ctrl else active_profile.uvc_controls.get("auto_exposure", 1)
            adaptive_enabled = bool(active_profile.adaptive_exposure.enabled)
            if auto_exp_val is not None and int(auto_exp_val) != 1:
                adaptive_enabled = False
            label = "Face-Priority Auto Brightness"
            controls.insert(
                0,
                {
                    "name": "adaptive_exposure_enabled",
                    "label": label,
                    "type": "bool",
                    "value": int(adaptive_enabled),
                    "default": int(active_profile.adaptive_exposure.enabled),
                    "minimum": 0,
                    "maximum": 1,
                    "step": 1,
                    "options": [],
                    "flags": [],
                    "inactive": False,
                    "read_only": False,
                    "source": "software",
                },
            )
        return {
            "camera_index": int(camera_index),
            "camera_name": self._camera_name_hint_for_index(camera_index) or f"Camera {camera_index}",
            "profile_id": camera_cfg.profile_id,
            "controls": controls,
        }

    def set_camera_control(self, camera_index: int, name: str, value: int | float | bool) -> dict:
        from .camera_controls import set_camera_control

        normalized_name = str(name).strip()
        if normalized_name == "adaptive_exposure_enabled":
            enabled = bool(value)
            self.job_manager.set_camera_adaptive_exposure(camera_index, enabled)
            if enabled:
                # Face-Priority requires manual shutter speed mode (auto_exposure=1) and default shutter
                try:
                    camera_cfg = self._resolved_camera_config_for_index(camera_index)
                    active_profile = camera_cfg.active_profile()
                    target_shutter = (
                        active_profile.adaptive_exposure.target_shutter_exposure
                        or active_profile.adaptive_exposure.max_shutter_exposure
                        or (30 if "arducam" in active_profile.doorway_role else 150)
                    )
                    set_camera_control(camera_index, "auto_exposure", 1)
                    set_camera_control(camera_index, "exposure_time_absolute", target_shutter)
                    self.job_manager.set_camera_control_state(camera_index, "auto_exposure", 1)
                    self.job_manager.set_camera_control_state(camera_index, "exposure_time_absolute", target_shutter)
                    self._persist_camera_control(camera_index, "auto_exposure", 1)
                    self._persist_camera_control(camera_index, "exposure_time_absolute", target_shutter)
                except Exception:
                    pass
        elif normalized_name == "low_light_denoise_enabled":
            self.job_manager.set_camera_denoiser_enabled(camera_index, bool(value))
        elif normalized_name in {"flip_vertical", "flip_horizontal"}:
            camera_cfg = self._resolved_camera_config_for_index(camera_index)
            vertical, horizontal = self.job_manager.camera_orientation(camera_index, camera_cfg)
            if normalized_name == "flip_vertical":
                vertical = bool(value)
            else:
                horizontal = bool(value)
            self.job_manager.set_camera_orientation(
                camera_index,
                flip_vertical=vertical,
                flip_horizontal=horizontal,
            )
        else:
            set_camera_control(camera_index, normalized_name, value)
            self.job_manager.set_camera_control_state(camera_index, normalized_name, value)
            if normalized_name == "auto_exposure" and int(value) != 1:
                # Turning on hardware Auto Exposure disables software Face-Priority
                self.job_manager.set_camera_adaptive_exposure(camera_index, False)
                self._persist_camera_control(camera_index, "adaptive_exposure_enabled", False)
        self._persist_camera_control(camera_index, normalized_name, value)
        return self.camera_controls(camera_index)

    def _persist_camera_control(self, camera_index: int, name: str, value: int | float | bool) -> None:
        if self.config_path is None or not self.config_path.exists():
            return
        payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        camera_payload = payload.setdefault("camera", {})
        camera_cfg = load_config(self.config_path).camera
        profile_id = camera_cfg.resolved_profile_id(self._camera_name_hint_for_index(camera_index))
        if profile_id == "default":
            target = camera_payload
        else:
            target = camera_payload.setdefault("profiles", {}).setdefault(profile_id, {})
        if name == "adaptive_exposure_enabled":
            adaptive_payload = target.setdefault("adaptive_exposure", {})
            adaptive_payload["available"] = True
            adaptive_payload["enabled"] = bool(value)
        elif name == "low_light_denoise_enabled":
            target[name] = bool(value)
        elif name in {"flip_vertical", "flip_horizontal"}:
            target[name] = bool(value)
        else:
            target.setdefault("uvc_controls", {})[name] = value
        temporary = self.config_path.with_suffix(self.config_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.config_path)
        self.config = load_config(self.config_path)

    def preview_camera(self, camera_index: int) -> dict:
        from .adaptive_exposure import create_adaptive_exposure_controller
        from .camera_denoise import create_camera_denoiser
        with self.preview_lock:
            session = self.preview_sessions.get(camera_index)
            if session is None:
                camera_cfg = self._resolved_camera_config_for_index(camera_index)
                capture, capture_report = self._probe_camera_capture(camera_index)
                if capture is None:
                    raise RuntimeError("Unable to open camera for preview")
                exposure_controller = create_adaptive_exposure_controller(
                    camera_index,
                    camera_cfg.active_profile(),
                )
                self.job_manager._register_adaptive_exposure_controller(
                    camera_index,
                    exposure_controller,
                )
                session = {
                    "capture": capture,
                    "config": camera_cfg,
                    "denoiser": (
                        create_camera_denoiser(camera_cfg, enabled=True)
                        if self.job_manager.camera_denoiser_enabled(camera_index, camera_cfg)
                        else None
                    ),
                    "denoise_enabled": self.job_manager.camera_denoiser_enabled(camera_index, camera_cfg),
                    "exposure_controller": exposure_controller,
                    "report": capture_report,
                }
                self.preview_sessions[camera_index] = session

            capture = session.get("capture")
        if capture is None:
            raise RuntimeError("Camera preview is unavailable")

        read_started = time.perf_counter()
        ok, frame = capture.read()
        captured_at_monotonic = time.monotonic()
        read_ms = (time.perf_counter() - read_started) * 1000.0
        if not ok or frame is None or frame.size == 0:
            with self.preview_lock:
                self._release_preview_capture_locked(camera_index)
            raise RuntimeError("Camera preview frame is unavailable")
        camera_cfg = session.get("config") or self._resolved_camera_config_for_index(camera_index)
        normalize_started = time.perf_counter()
        frame = np.ascontiguousarray(self.job_manager.normalize_camera_frame(camera_index, frame, camera_cfg))
        exposure_controller = session.get("exposure_controller")
        frame_sequence = getattr(capture, "last_delivered_frame_counter", None)
        exposure_metrics = (
            exposure_controller.observe(
                frame,
                (),
                captured_at=captured_at_monotonic,
                frame_id=None if frame_sequence is None else int(frame_sequence),
            )
            if exposure_controller is not None
            else {}
        )
        denoise_enabled = self.job_manager.camera_denoiser_enabled(camera_index, camera_cfg)
        denoiser = session.get("denoiser")
        was_denoise_enabled = bool(session.get("denoise_enabled"))
        if denoise_enabled:
            if denoiser is None:
                denoiser = create_camera_denoiser(camera_cfg, enabled=True)
                session["denoiser"] = denoiser
            if denoiser is not None and not was_denoise_enabled:
                denoiser.reset()
            denoise_result = denoiser.process(frame) if denoiser is not None else None
        else:
            if denoiser is not None and was_denoise_enabled:
                denoiser.reset()
            denoise_result = None
        session["denoise_enabled"] = denoise_enabled
        normalize_ms = (time.perf_counter() - normalize_started) * 1000.0

        width = int(frame.shape[1])
        height = int(frame.shape[0])
        fps = float(capture.get(5) or 0.0)
        capture_report = session.get("report")
        if capture_report is not None and capture_report.get("backend") == "GSTREAMER":
            # OpenCV's GStreamer backend does not implement these properties;
            # querying them emits a warning on every preview frame. The native
            # exposure controller remains authoritative for the actual values.
            exposure = None
            auto_exposure = None
        else:
            exposure = float(capture.get(cv2.CAP_PROP_EXPOSURE) or 0.0)
            auto_exposure = float(capture.get(cv2.CAP_PROP_AUTO_EXPOSURE) or 0.0)
        frame_timestamp_ms = getattr(capture, "last_delivered_frame_timestamp_ms", None)
        return {
            "frame": frame,
            "width": width,
            "height": height,
            "fps": round(fps, 2) if fps > 0 else None,
            "backend": None if capture_report is None else capture_report.get("backend"),
            "fourcc": None if capture_report is None else capture_report.get("fourcc"),
            "requested_width": None if capture_report is None else capture_report.get("requested_width"),
            "requested_height": None if capture_report is None else capture_report.get("requested_height"),
            "requested_fps": None if capture_report is None else capture_report.get("requested_fps"),
            "requested_backend": None if capture_report is None else capture_report.get("requested_backend"),
            "requested_fourcc": None if capture_report is None else capture_report.get("requested_fourcc"),
            "profile_id": None if capture_report is None else capture_report.get("profile_id"),
            "exposure": exposure,
            "auto_exposure": auto_exposure,
            "frame_sequence": None if frame_sequence is None else int(frame_sequence),
            "frame_timestamp_ms": None if frame_timestamp_ms is None else round(float(frame_timestamp_ms), 2),
            "read_ms": round(float(read_ms), 3),
            "normalize_ms": round(float(normalize_ms), 3),
            "camera_denoise_enabled": denoise_enabled,
            "camera_denoise_active": None if denoise_result is None else denoise_result.active,
            "camera_denoise_metric": None if denoise_result is None else round(denoise_result.metric, 3),
            "camera_denoise_ms": None if denoise_result is None else round(denoise_result.processing_ms, 3),
            **exposure_metrics,
        }

    def stop_camera_preview(self, camera_index: int | None = None) -> None:
        with self.preview_lock:
            self._release_preview_capture_locked(camera_index)

    def list_stress_presets(self) -> dict:
        return {"stress_presets": self.benchmark_manager.list_stress_presets()}

    def list_benchmark_events(self) -> dict:
        return {"events": self.benchmark_manager.list_events()}

    def create_benchmark_event(self, title: str, notes: str = "") -> dict:
        return {"event": self.benchmark_manager.create_event(title, notes)}

    def get_benchmark_event(self, event_id: str) -> dict:
        event = self.benchmark_manager.get_event(event_id)
        if event is None:
            raise KeyError("Benchmark event not found")
        return {"event": event}

    def add_benchmark_view(
        self,
        *,
        event_id: str,
        source_path: str | Path,
        original_name: str,
        label: str,
        camera_role: str,
        expected_direction: str
    ) -> dict:
        view = self.benchmark_manager.add_view(
            event_id=event_id,
            source_path=Path(source_path),
            original_name=original_name,
            label=label,
            camera_role=camera_role,
            expected_direction=expected_direction
        )
        event = self.benchmark_manager.get_event(event_id)
        return {"view": view, "event": event}

    def create_benchmark_variants(self, view_id: str, stress_preset_ids: list[str]) -> dict:
        variants = self.benchmark_manager.create_variants_for_view(view_id, stress_preset_ids)
        source_event_id = variants[0]["event_id"] if variants else None
        event = None if source_event_id is None else self.benchmark_manager.get_event(source_event_id)
        return {"variants": variants, "event": event}

    def list_benchmark_suites(self) -> dict:
        return {"suites": self.benchmark_manager.list_suites()}

    def create_benchmark_suite(
        self,
        *,
        name: str,
        event_ids: list[str],
        preset_ids: list[str],
        stress_preset_ids: list[str]
    ) -> dict:
        suite = self.benchmark_manager.create_suite(
            name=name,
            event_ids=event_ids,
            preset_ids=preset_ids,
            stress_preset_ids=stress_preset_ids,
            preset_lookup=self.preset_payload_for_id,
            config_loader=self.app_config_from_payload,
            store_for_config=self.store_for_config
        )
        return {"suite": suite}

    def get_benchmark_suite(self, suite_id: str) -> dict:
        suite = self.benchmark_manager.get_suite(suite_id)
        if suite is None:
            raise KeyError("Benchmark suite not found")
        return {"suite": suite}

    def update_benchmark_case_review(
        self,
        *,
        case_id: str,
        identity_correct: bool | None,
        direction_correct: bool | None,
        usable_for_prod: bool | None,
        notes: str
    ) -> dict:
        case = self.benchmark_manager.update_case_review(
            case_id=case_id,
            identity_correct=identity_correct,
            direction_correct=direction_correct,
            usable_for_prod=usable_for_prod,
            notes=notes
        )
        return {"case": case}
