from __future__ import annotations

import numpy as np
import pytest

from jetson.maintenance import migrate_adaface_webface12m as migration
from smartcampus.face.identity import EnrollmentRegistry, EnrollmentStore


def _store(backend: str, label: str) -> EnrollmentStore:
    store = EnrollmentStore([], embedding_backend=backend)
    store.add(label, [np.array([1.0, 0.0], dtype=np.float32)], backend)
    return store


def test_source_store_refuses_ambiguous_populated_namespaces() -> None:
    registry = EnrollmentRegistry({
        migration.ADAFACE_MS1MV2_BACKEND_ID: _store(migration.ADAFACE_MS1MV2_BACKEND_ID, "alice"),
        migration.LEGACY_ADAFACE_MS1MV2_BACKEND_ID: _store(migration.LEGACY_ADAFACE_MS1MV2_BACKEND_ID, "bob"),
    })

    with pytest.raises(RuntimeError, match="Ambiguous source stores"):
        migration._source_store(registry)


def test_source_store_accepts_the_only_legacy_namespace() -> None:
    backend = migration.LEGACY_ADAFACE_WEBFACE12M_BACKEND_ID
    registry = EnrollmentRegistry({backend: _store(backend, "alice")})

    source_backend, source = migration._source_store(registry)

    assert source_backend == backend
    assert source is registry.stores[backend]
    assert source.labels() == ["alice"]


def test_engine_state_check_fails_closed_when_systemctl_is_missing(monkeypatch) -> None:
    def missing_systemctl(*_args, **_kwargs):
        raise FileNotFoundError("systemctl")

    monkeypatch.setattr(migration.subprocess, "run", missing_systemctl)

    with pytest.raises(RuntimeError, match="systemctl is unavailable"):
        migration._engine_is_running()
