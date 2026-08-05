from __future__ import annotations

import numpy as np

from smartcampus.hosted_enrollment import _identity_payload, _is_source_backed_identity
from smartcampus.identity import EnrollmentSample


def test_identity_payload_keeps_model_namespace_and_source_provenance() -> None:
    sample = EnrollmentSample(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        source_session_id="session-1",
        source_object_key="enrollment/session-1/000.jpg",
        source_sha256="b" * 64,
        source_media_manifest_hash="c" * 64,
    )
    manifest = {
        "backendNamespace": "adaface-test-rgb-v1",
        "checkpointName": "test.pt",
        "checkpointSha256": "d" * 64,
        "inputColorSpace": "RGB",
        "preprocessingVersion": "test-v1",
        "alignmentVersion": "test-align-v1",
        "embeddingDimension": 2,
        "enrollmentPipelineVersion": "test-enrollment-v1",
        "sourceMediaManifestHash": "c" * 64,
    }

    payload = _identity_payload(
        "alice",
        [sample.embedding],
        model_manifest=manifest,
        samples=[sample],
    )

    assert payload["modelManifest"] == manifest
    assert payload["embeddingProvenance"] == [{
        "embeddingKey": payload["embeddingKeys"][0],
        "role": "sample",
        "sourceSessionId": "session-1",
        "sourceObjectKey": "enrollment/session-1/000.jpg",
        "sourceSha256": "b" * 64,
        "sourceMediaManifestHash": "c" * 64,
    }]


def test_source_backed_identity_is_required_for_replacement() -> None:
    sample = EnrollmentSample(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        source_session_id="session-1",
        source_object_key="enrollment/session-1/000.jpg",
        source_sha256="b" * 64,
        source_media_manifest_hash="c" * 64,
    )
    payload = _identity_payload(
        "alice",
        [sample.embedding],
        model_manifest={"sourceMediaManifestHash": "c" * 64},
        samples=[sample],
    )

    assert _is_source_backed_identity(payload) is True
    payload.pop("embeddingProvenance")
    assert _is_source_backed_identity(payload) is False
