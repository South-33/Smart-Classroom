from __future__ import annotations

import json
import logging
from pathlib import Path
import threading
from typing import Any

from .gpu_queue import EnrollmentEmbedderProxy, LowPriorityGpuQueue
from ..face.backend_ids import backend_id_for_name
from ..config import AppConfig
from ..face.hosted_enrollment import (
    HostedEnrollmentSync,
    _hosted_enrollment_env,
)
from ..face.identity import EnrollmentRegistry
from ..system_resources import system_memory_snapshot
from ..face.profile_images import delete_profile_image, rename_profile_image


logger = logging.getLogger(__name__)


class EdgeRuntimeAdapter:
    """Narrow compatibility surface for the existing Convex/R2 protocol."""

    def __init__(
        self,
        *,
        config_path: Path,
        config: AppConfig,
        registry_path: Path,
        registry: EnrollmentRegistry,
        registry_lock: threading.RLock,
        embedder_proxy: EnrollmentEmbedderProxy,
        memory_warning_mib: int,
        memory_critical_mib: int,
    ) -> None:
        self.config_path = config_path
        self.config = config
        self.registry_path = registry_path
        self.enrollment_registry = registry
        self.enrollment_lock = registry_lock
        # The sync worker holds this across a staged enrollment transaction. Control
        # mutations take the same lock so they cannot be overwritten by a
        # commit based on an older staged store.  RLock is required because the
        # sync worker and the runtime helpers intentionally nest this boundary.
        self.inference_admission_lock = threading.RLock()
        self._embedder_proxy = embedder_proxy
        self.memory_warning_mib = memory_warning_mib
        self.memory_critical_mib = memory_critical_mib
        self._staged_store = None

    def system_resources(self) -> dict[str, Any]:
        return system_memory_snapshot(
            warning_mib=self.memory_warning_mib,
            critical_mib=self.memory_critical_mib,
        )

    def has_active_inference_jobs(self) -> bool:
        return True

    def active_face_embedder(self) -> EnrollmentEmbedderProxy:
        return self._embedder_proxy

    def store_for_config(self, config: AppConfig):
        backend = backend_id_for_name(
            config.model.face_backend,
            adaface_model_path=config.model.adaface_model_path,
        )
        with self.inference_admission_lock:
            with self.enrollment_lock:
                live = self.enrollment_registry.get_store(backend)
                self._staged_store = type(live).from_payload(live.to_payload())
                return self._staged_store

    def _reload_enrollment_registry_if_changed_locked(self) -> bool:
        return False

    def discard_staged_enrollment_store(self) -> None:
        with self.inference_admission_lock:
            with self.enrollment_lock:
                self._staged_store = None

    def _save_enrollment_registry_locked(self) -> None:
        if self._staged_store is not None:
            staged = self._staged_store
            self.enrollment_registry.save_with_store(self.registry_path, staged)
            self.enrollment_registry.replace_store(staged)
            self._staged_store = None
            return
        self.enrollment_registry.save(self.registry_path)

    def _remove_profile_image_if_unused(self, label: str) -> None:
        still_registered = any(
            record.label == label
            for store in self.enrollment_registry.stores.values()
            for record in store.records
        )
        if still_registered:
            return
        try:
            delete_profile_image(label, registry_path=self.registry_path)
        except OSError as exc:
            logger.warning("Could not remove profile thumbnail for %s: %s", label, exc)

    def delete_active_enrollment(self, label: str, embedding_backend: str) -> bool:
        with self.inference_admission_lock:
            with self.enrollment_lock:
                changed = self.enrollment_registry.get_store(embedding_backend).delete(label)
                if changed:
                    self._save_enrollment_registry_locked()
                    self._remove_profile_image_if_unused(label)
                return changed

    def rename_active_enrollment(
        self,
        old_label: str,
        new_label: str,
        embedding_backend: str,
    ) -> bool:
        with self.inference_admission_lock:
            with self.enrollment_lock:
                changed = self.enrollment_registry.get_store(embedding_backend).rename(
                    old_label,
                    new_label,
                )
                if changed:
                    self._save_enrollment_registry_locked()
                    try:
                        rename_profile_image(
                            old_label,
                            new_label,
                            registry_path=self.registry_path,
                        )
                    except OSError as exc:
                        logger.warning(
                            "Could not rename profile thumbnail %s -> %s: %s",
                            old_label,
                            new_label,
                            exc,
                        )
                return changed

    def set_active_enrollment_enabled(
        self,
        label: str,
        enabled: bool,
        embedding_backend: str,
    ) -> bool:
        with self.inference_admission_lock:
            with self.enrollment_lock:
                found = self.enrollment_registry.get_store(embedding_backend).set_enabled(
                    label,
                    enabled,
                )
                if found:
                    self._save_enrollment_registry_locked()
                return found

    def set_active_enrollment_role(
        self,
        label: str,
        role: str,
        embedding_backend: str,
    ) -> bool:
        with self.inference_admission_lock:
            with self.enrollment_lock:
                found = self.enrollment_registry.get_store(embedding_backend).set_role(
                    label,
                    role,
                )
                if found:
                    self._save_enrollment_registry_locked()
                return found

    def set_active_enrollment_roles(
        self,
        label: str,
        roles: list[str],
        embedding_backend: str,
    ) -> bool:
        with self.inference_admission_lock:
            with self.enrollment_lock:
                found = self.enrollment_registry.get_store(embedding_backend).set_roles(
                    label,
                    roles,
                )
                if found:
                    self._save_enrollment_registry_locked()
                return found

    def clear_active_enrollment(self, embedding_backend: str) -> None:
        with self.inference_admission_lock:
            with self.enrollment_lock:
                store = self.enrollment_registry.get_store(embedding_backend)
                labels = [record.label for record in store.records]
                store.clear()
                self._save_enrollment_registry_locked()
                for label in labels:
                    self._remove_profile_image_if_unused(label)


class EdgeEnrollmentService:
    def __init__(
        self,
        *,
        sync: HostedEnrollmentSync,
        runtime: EdgeRuntimeAdapter,
        gpu_queue: LowPriorityGpuQueue,
    ) -> None:
        self.sync = sync
        self.runtime = runtime
        self.gpu_queue = gpu_queue

    @classmethod
    def from_env(
        cls,
        *,
        config_path: Path,
        config: AppConfig,
        registry_path: Path,
        registry: EnrollmentRegistry,
        registry_lock: threading.RLock,
        face_embedder: Any,
        gpu_queue: LowPriorityGpuQueue,
        retry_seconds: float = 2.0,
        memory_warning_mib: int = 1024,
        memory_critical_mib: int = 512,
        env_paths: list[Path] | None = None,
    ) -> "EdgeEnrollmentService | None":
        values = _hosted_enrollment_env(env_paths)
        convex_url = values.get("CONVEX_URL") or values.get("VITE_CONVEX_URL")
        if not convex_url:
            return None
        proxy = EnrollmentEmbedderProxy(
            face_embedder.backend_id,
            gpu_queue,
            max_embedding_batch_size=getattr(
                face_embedder,
                "max_embedding_batch_size",
                None,
            ),
            max_detection_batch_size=getattr(
                face_embedder,
                "max_detection_batch_size",
                1,
            ),
            detection_preparer=getattr(
                face_embedder,
                "prepare_detection_batch",
                None,
            ),
            detection_finisher=getattr(
                face_embedder,
                "finish_prepared_detection_batch",
                None,
            ),
        )
        runtime = EdgeRuntimeAdapter(
            config_path=config_path,
            config=config,
            registry_path=registry_path,
            registry=registry,
            registry_lock=registry_lock,
            embedder_proxy=proxy,
            memory_warning_mib=memory_warning_mib,
            memory_critical_mib=memory_critical_mib,
        )
        sync = HostedEnrollmentSync(
            runtime=runtime,
            convex_url=convex_url,
            worker_token=values.get("MODEL_WORKER_TOKEN"),
            retry_seconds=retry_seconds,
            limit=1,
            logger=lambda message: logger.info("%s", message),
        )
        return cls(sync=sync, runtime=runtime, gpu_queue=gpu_queue)

    def start(self) -> None:
        self._flush_local_tombstones()
        self.sync.start()

    def close(self) -> None:
        self.sync.stop()

    def snapshot(self) -> dict[str, Any]:
        return self.sync.snapshot()

    def delete_identity(self, embedding_backend: str, label: str) -> None:
        with self.runtime.inference_admission_lock:
            self.sync.delete_identity(embedding_backend, label)

    def rename_identity(
        self,
        embedding_backend: str,
        old_label: str,
        new_label: str,
    ) -> None:
        with self.runtime.inference_admission_lock:
            self.sync.rename_identity(embedding_backend, old_label, new_label)

    def set_identity_enabled(
        self,
        embedding_backend: str,
        label: str,
        enabled: bool,
    ) -> None:
        with self.runtime.inference_admission_lock:
            self.sync.set_identity_enabled(embedding_backend, label, enabled)

    def set_identity_role(
        self,
        embedding_backend: str,
        label: str,
        role: str,
    ) -> None:
        with self.runtime.inference_admission_lock:
            self.sync.set_identity_role(embedding_backend, label, role)

    def set_identity_roles(
        self,
        embedding_backend: str,
        label: str,
        roles: list[str],
    ) -> None:
        with self.runtime.inference_admission_lock:
            self.sync.set_identity_roles(embedding_backend, label, roles)

    def retry(self, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("session_id is required")
        self.sync.retry_session(session_id)

    def _flush_local_tombstones(self) -> None:
        path = self.runtime.registry_path.with_name("identity_tombstones.json")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            labels = list((payload.get("labels") or {}).keys())
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return
        if not labels or not self.sync.worker_token:
            return
        for label in labels:
            self.sync.delete_identity(self.runtime._embedder_proxy.backend_id, str(label))
        path.unlink(missing_ok=True)
