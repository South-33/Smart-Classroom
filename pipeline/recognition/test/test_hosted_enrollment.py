from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

import pipeline.recognition.hosted_enrollment as hosted
from pipeline.recognition.hosted_enrollment import (
    HostedEnrollmentAlreadyClaimed,
    HostedEnrollmentSync,
    _identity_payload,
    _is_source_backed_identity,
    process_uploaded_session,
)
from pipeline.recognition.identity import (
    EnrollmentRegistry,
    EnrollmentSample,
    EnrollmentStore,
)


def _trusted_browser_guidance(bucket: str) -> dict[str, object]:
    relative = {
        "frontal": (0.0, 0.0),
        "left_34": (-22.0, 0.0),
        "left": (-44.0, 0.0),
        "right_34": (22.0, 0.0),
        "right": (44.0, 0.0),
        "vertical": (0.0, 22.0),
        "down": (0.0, -17.0),
    }[bucket]
    return {
        "poseBucket": bucket,
        "yaw": relative[0],
        "pitch": relative[1],
        "roll": 0.0,
        "relativeYaw": relative[0],
        "relativePitch": relative[1],
        "relativeRoll": 0.0,
        "centerOffset": 0.04,
        "scale": 0.42,
        "blurScore": 150.0,
        "faceCount": 1,
        "guideOk": True,
        "neutralCalibrated": True,
        "captureEligible": True,
        "poseTrusted": True,
        "phase": "left",
        "sequenceProgress": 0.4,
        "qualityScore": 0.9,
    }


def test_source_quality_survives_cloud_identity_round_trip() -> None:
    sample = EnrollmentSample(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        quality_score=.81, face_size=140, face_confidence=.92,
        blur_score=90.0, brightness_score=115.0, bucket="candidate_left",
        frame_index=123, timestamp_ms=4567.0, source_track_id=7,
        source_session_id="session", source_object_key="face.png",
        source_sha256="a" * 64, source_media_manifest_hash="b" * 64,
    )
    payload = _identity_payload("sample", [sample.embedding], model_manifest={}, samples=[sample])
    restored = hosted._samples_from_source_backed_identity(payload)[0]
    assert restored.quality_score == sample.quality_score
    assert restored.face_size == sample.face_size
    assert restored.bucket == sample.bucket
    assert restored.frame_index == sample.frame_index
    assert restored.source_sha256 == sample.source_sha256


def _direct_browser_guidance(bucket: str) -> dict[str, object]:
    yaw_pitch = {
        "frontal": (0.0, 0.0),
        "left_34": (-22.0, 0.0),
        "left": (-48.0, 0.0),
        "right_34": (22.0, 0.0),
        "right": (39.7, 3.1),
        "vertical": (0.0, 22.6),
        "down": (-6.2, -19.2),
    }[bucket]
    return {
        "poseBucket": "up" if bucket == "vertical" else bucket,
        "yaw": yaw_pitch[0],
        "pitch": yaw_pitch[1],
        "roll": 0.0,
        "centerOffset": 0.08,
        "scale": 0.31,
        "brightnessMean": 105.0,
        "brightnessStd": 62.0,
        "blurScore": 1500.0,
        "stability": 0.019,
        "faceCount": 1,
        "guideOk": True,
    }


def test_hosted_browser_pose_is_not_trusted_without_complete_capture_evidence() -> None:
    frames = [{
        "poseBucket": "left",
        "timestampMs": 1000,
        "guidance": {"poseBucket": "left", "guideOk": True},
    }]

    timeline = hosted.timeline_from_frames(frames)

    assert timeline[0]["trusted_pose"] is False


def test_hosted_browser_pose_is_trusted_only_after_strict_relative_pose_gate() -> None:
    guidance = _trusted_browser_guidance("left")
    frames = [{"poseBucket": "left", "timestampMs": 1000, "guidance": guidance}]

    timeline = hosted.timeline_from_frames(frames)

    assert timeline[0]["trusted_pose"] is True
    assert timeline[0]["guidance"]["neutralCalibrated"] is True

    guidance["faceCount"] = 2
    assert hosted.timeline_from_frames(frames)[0]["trusted_pose"] is False
    guidance["faceCount"] = 1
    guidance["relativeYaw"] = -8.0
    assert hosted.timeline_from_frames(frames)[0]["trusted_pose"] is False

    guidance = _trusted_browser_guidance("left")
    guidance["blurScore"] = 59.0
    assert hosted._browser_pose_metadata_trusted("left", guidance) is False
    guidance["blurScore"] = 60.0
    assert hosted._browser_pose_metadata_trusted("left", guidance) is True


def test_current_four_pose_browser_trust_uses_the_same_60_focus_floor() -> None:
    for bucket in ("frontal", "vertical", "left_34", "right_34"):
        guidance = _trusted_browser_guidance(bucket)
        guidance["blurScore"] = 59.0
        assert hosted._browser_pose_metadata_trusted(bucket, guidance) is False
        guidance["blurScore"] = 60.0
        assert hosted._browser_pose_metadata_trusted(bucket, guidance) is True


def test_existing_neutral_calibrated_sessions_without_hold_progress_still_finish() -> None:
    guidance = _trusted_browser_guidance("left_34")
    guidance["brightnessMean"] = 135.0
    guidance["brightnessStd"] = 42.0
    guidance["stability"] = 0.008
    guidance["relativeYaw"] = -34.0  # Accepted by the older, wider band.
    assert hosted._browser_pose_metadata_trusted("left_34", guidance) is True
    guidance["stability"] = 0.018
    assert hosted._browser_pose_metadata_trusted("left_34", guidance) is False


def test_hosted_direct_sweep_pose_trusts_sharp_motion_without_hold() -> None:
    guidance = _direct_browser_guidance("right")
    frames = [{"poseBucket": "right", "timestampMs": 1000, "guidance": guidance}]

    timeline = hosted.timeline_from_frames(frames)

    assert timeline[0]["trusted_pose"] is True

    guidance["stability"] = 0.06
    assert hosted.timeline_from_frames(frames)[0]["trusted_pose"] is False


def test_hosted_direct_sweep_normalizes_up_bucket() -> None:
    guidance = _direct_browser_guidance("vertical")
    frames = [{"poseBucket": "vertical", "timestampMs": 1000, "guidance": guidance}]

    timeline = hosted.timeline_from_frames(frames)

    assert timeline[0]["trusted_pose"] is True
    assert timeline[0]["guidance"]["poseBucket"] == "up"


def test_timeline_does_not_reorder_source_frames_by_capture_time() -> None:
    frames = [
        {"poseBucket": "frontal", "timestampMs": 100},
        {"poseBucket": "vertical", "timestampMs": 400},
        {"poseBucket": "left_34", "timestampMs": 300},
        {"poseBucket": "right_34", "timestampMs": 200},
    ]
    result = hosted.timeline_from_frames(frames)
    assert [item["bucket"] for item in result] == ["frontal", "vertical", "left_34", "right_34"]


def test_hosted_vertical_pose_gate_uses_moderate_bounded_pitch() -> None:
    up = _trusted_browser_guidance("vertical")
    down = _trusted_browser_guidance("down")

    for pitch in (20.0, 25.0, 30.0):
        up["relativePitch"] = pitch
        assert hosted._browser_pose_metadata_trusted("vertical", up) is True
    for pitch in (19.9, 30.1, 36.0):
        up["relativePitch"] = pitch
        assert hosted._browser_pose_metadata_trusted("vertical", up) is False

    for pitch in (-20.0, -17.0, -14.0):
        down["relativePitch"] = pitch
        assert hosted._browser_pose_metadata_trusted("down", down) is True
    for pitch in (-28.0, -20.1, -13.9):
        down["relativePitch"] = pitch
        assert hosted._browser_pose_metadata_trusted("down", down) is False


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


def test_worker_calls_fail_closed_without_a_token() -> None:
    with pytest.raises(RuntimeError, match="MODEL_WORKER_TOKEN"):
        hosted.worker_args(None)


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


def test_uploaded_session_claim_is_atomic_before_source_work() -> None:
    class Client:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def query(self, path, _args):
            self.calls.append(("query", path))
            return {
                "studentId": "student-1",
                "frames": [{"uploaded": True, "objectKey": "enrollment/session/0.jpg"}],
            }

        def mutation(self, path, args):
            self.calls.append(("mutation", path))
            assert path == "enrollment:claimUploadedSessionForWorker"
            assert len(args["claimId"]) == 32
            return {"claimed": False, "status": "processing"}

        def action(self, path, _args):
            raise AssertionError(f"source action should not run after a lost claim: {path}")

    client = Client()
    with pytest.raises(HostedEnrollmentAlreadyClaimed, match="already processing"):
        process_uploaded_session(client, SimpleNamespace(), "session-1", "token")

    assert client.calls == [
        ("query", "enrollment:getSessionForWorker"),
        ("mutation", "enrollment:claimUploadedSessionForWorker"),
    ]


def test_frame_downloads_are_bounded_and_parallel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [
        {"uploaded": True, "objectKey": f"enrollment/session-1/{index}.jpg"}
        for index in range(3)
    ]

    class Client:
        def __init__(self) -> None:
            self.claim_id: str | None = None

        def query(self, path, _args):
            assert path == "enrollment:getSessionForWorker"
            return {"studentId": "student-1", "frames": frames}

        def mutation(self, path, args):
            if path == "enrollment:claimUploadedSessionForWorker":
                self.claim_id = args["claimId"]
                return {"claimed": True, "status": "processing"}
            assert path == "enrollment:updateProcessingStatus"
            assert args["processingClaimId"] == self.claim_id
            return None

        def action(self, path, _args):
            if path == "r2:verifySourceMediaForWorker":
                return {
                    "sourceMediaState": "verified",
                    "sourceMediaManifestHash": "c" * 64,
                    "results": [
                        {
                            "objectKey": frame["objectKey"],
                            "status": "verified",
                            "sha256": "a" * 64,
                            "sizeBytes": 1,
                        }
                        for frame in frames
                    ],
                }
            if path == "r2:createFrameDownloadUrls":
                return {
                    "downloads": [
                        {"objectKey": frame["objectKey"], "url": f"https://example/{index}"}
                        for index, frame in enumerate(frames)
                    ]
                }
            raise AssertionError(path)

    active = 0
    max_active = 0
    active_lock = threading.Lock()

    def fake_download(_url: str, target: Path):
        nonlocal active, max_active
        with active_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.05)
            target.write_bytes(b"x")
            return {"sha256": "a" * 64, "size_bytes": 1}
        finally:
            with active_lock:
                active -= 1

    monkeypatch.setattr(hosted, "download_frame", fake_download)
    monkeypatch.setattr(hosted, "default_enrollment_config", lambda _runtime: object())
    monkeypatch.setattr(
        hosted,
        "enroll_from_frame_files",
        lambda **_kwargs: SimpleNamespace(
            status="failed",
            accepted_samples=[],
            accepted_count=0,
            saved_embedding_count=0,
            template_embedding_count=0,
            quality_score=None,
            latest_rejection_reason="test rejection",
            label="student-1",
            embedding_backend="test",
        ),
    )
    monkeypatch.setattr(
        hosted,
        "video_enrollment_result_payload",
        lambda result, _store: {
            "status": result.status,
            "registered_label": result.label,
            "accepted_count": result.accepted_count,
            "target_count": 7,
            "saved_embedding_count": result.saved_embedding_count,
            "latest_rejection_reason": result.latest_rejection_reason,
            "quality_score": None,
        },
    )
    runtime = SimpleNamespace(
        store_for_config=lambda _config: object(),
        enrollment_lock=threading.RLock(),
        registry_path=tmp_path / "registry.json",
    )

    client = Client()
    payload = process_uploaded_session(client, runtime, "session-1", "token")

    assert max_active >= 2
    assert payload["phase_seconds"]["download"] < 0.14
    assert payload["processing_seconds"] >= payload["phase_seconds"]["download"]


def test_processing_derivative_download_keeps_source_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_key = "enrollment/session-1/000.jpg"
    processing_key = "enrollment/session-1/000.process.jpg"
    frame = {
        "uploaded": True,
        "objectKey": source_key,
        "processingObjectKey": processing_key,
        "processingVariant": "jpeg-max720-v1",
        "processingUploadedAt": 1,
        "processingSizeBytes": 4,
        "processingSha256": "b" * 64,
    }
    verification = {
        source_key: {
            "objectKey": source_key,
            "status": "verified",
            "sha256": "a" * 64,
            "sizeBytes": 9,
        }
    }

    class Client:
        def action(self, path, args):
            assert path == "r2:createFrameDownloadUrls"
            assert args["objectKeys"] == [processing_key]
            return {"downloads": [{"objectKey": processing_key, "url": "https://example/process"}]}

    def fake_download(_url: str, target: Path):
        target.write_bytes(b"fast")
        return {"sha256": "b" * 64, "size_bytes": 4}

    monkeypatch.setattr(hosted, "download_frame", fake_download)

    paths, metadata = hosted._download_session_frames(
        client=Client(),
        frames=[frame],
        verification_by_key=verification,
        session_id="session-1",
        token="token",
        source_manifest_hash="c" * 64,
        temp_path=tmp_path,
        use_processing_derivatives=True,
    )

    assert paths[0].read_bytes() == b"fast"
    assert metadata == [{
        "sessionId": "session-1",
        "objectKey": source_key,
        "sha256": "a" * 64,
        "sourceMediaManifestHash": "c" * 64,
    }]
    assert hosted._frame_has_supported_processing_derivative(frame)


def test_completed_session_renews_claim_before_cloud_and_local_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    frame = {"uploaded": True, "objectKey": "enrollment/session-1/0.jpg"}
    accepted_sample = SimpleNamespace(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        bucket="frontal",
        face_crop=None,
    )
    store = SimpleNamespace(
        records=[SimpleNamespace(label="student-1", embeddings=[accepted_sample.embedding], samples=[])],
        model_manifest=None,
        source_media_manifest_hash=lambda: "c" * 64,
    )

    class Client:
        def query(self, path, _args):
            assert path == "enrollment:getSessionForWorker"
            return {"studentId": "student-1", "frames": [frame]}

        def mutation(self, path, args):
            if path == "enrollment:claimUploadedSessionForWorker":
                calls.append("claim")
                return {"claimed": True, "status": "processing"}
            if path == "enrollment:renewProcessingClaimForWorker":
                calls.append("renew")
                return {"renewed": True, "status": "processing"}
            if path == "identitySync:replaceForWorker":
                calls.append("replace")
                assert args["workerToken"] == "token"
                return None
            if path == "enrollment:updateProcessingStatus":
                calls.append("complete")
                assert args["status"] == "completed"
                assert args["processingClaimId"]
                return None
            raise AssertionError(path)

        def action(self, path, _args):
            if path == "r2:verifySourceMediaForWorker":
                return {
                    "sourceMediaState": "verified",
                    "sourceMediaManifestHash": "c" * 64,
                    "results": [{
                        "objectKey": frame["objectKey"],
                        "status": "verified",
                        "sha256": "a" * 64,
                        "sizeBytes": 1,
                    }],
                }
            if path == "r2:createFrameDownloadUrls":
                return {"downloads": [{"objectKey": frame["objectKey"], "url": "https://example/0"}]}
            raise AssertionError(path)

    def fake_download(_url: str, target: Path):
        target.write_bytes(b"x")
        return {"sha256": "a" * 64, "size_bytes": 1}

    monkeypatch.setattr(hosted, "download_frame", fake_download)
    monkeypatch.setattr(
        hosted,
        "default_enrollment_config",
        lambda _runtime: SimpleNamespace(model=SimpleNamespace(adaface_model_path="model.onnx")),
    )
    monkeypatch.setattr(
        hosted,
        "enroll_from_frame_files",
        lambda **_kwargs: SimpleNamespace(
            status="completed",
            accepted_samples=[accepted_sample],
            accepted_count=1,
            saved_embedding_count=1,
            template_embedding_count=0,
            quality_score=0.9,
            latest_rejection_reason=None,
            label="student-1",
            embedding_backend="test",
        ),
    )
    monkeypatch.setattr(hosted, "build_embedding_model_manifest", lambda **_kwargs: {})
    monkeypatch.setattr(hosted, "_identity_payload", lambda *_args, **_kwargs: {"ok": True})
    monkeypatch.setattr(hosted, "_is_source_backed_identity", lambda _payload: True)
    monkeypatch.setattr(
        hosted,
        "video_enrollment_result_payload",
        lambda result, _store: {
            "status": result.status,
            "registered_label": result.label,
            "accepted_count": result.accepted_count,
            "target_count": 7,
            "saved_embedding_count": result.saved_embedding_count,
            "latest_rejection_reason": None,
            "quality_score": result.quality_score,
        },
    )
    runtime = SimpleNamespace(
        store_for_config=lambda _config: store,
        enrollment_lock=threading.RLock(),
        registry_path=tmp_path / "registry.json",
        _save_enrollment_registry_locked=lambda: calls.append("local_save"),
        discard_staged_enrollment_store=lambda: calls.append("discard"),
    )

    payload = process_uploaded_session(Client(), runtime, "session-1", "token")

    assert payload["status"] == "completed"
    assert calls == ["claim", "renew", "replace", "complete", "local_save"]


@pytest.mark.parametrize("local_save_fails", [False, True])
@pytest.mark.parametrize("publication_reply_lost", [False, True])
def test_reviewed_candidate_promotion_reuses_verified_source_and_existing_embeddings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_save_fails: bool,
    publication_reply_lost: bool,
) -> None:
    backend = "adaface-test-rgb-v1"
    source_hash = "c" * 64
    face_bytes = b"exact-native-face"
    uploads: list[tuple[str, bytes, str]] = []
    deleted: list[tuple[Path, str]] = []
    publications: list[dict] = []
    calls: list[str] = []

    monkeypatch.setattr(
        hosted,
        "candidate_profile_export",
        lambda _path, _encounter: {
            "profile_id": "profile-test",
            "encounter_ids": ["enc-1", "enc-2"],
            "backend_id": backend,
            "embedding_dim": 2,
            "reviewed_source_sha256s": [hosted.hashlib.sha256(face_bytes).hexdigest(), "d" * 64],
            "samples": [
                {
                    "capture_id": "capture-1",
                    "encounter_id": "enc-1",
                    "track_id": 1,
                    "frame_index": 10,
                    "timestamp_ms": 1_000.0,
                    "embedding": np.array([1.0, 0.0], dtype=np.float32),
                    "embedding_norm": 20.0,
                    "face_png": face_bytes,
                    "face_sha256": hosted.hashlib.sha256(face_bytes).hexdigest(),
                    "quality": {},
                },
                {
                    "capture_id": "capture-2",
                    "encounter_id": "enc-2",
                    "track_id": 2,
                    "frame_index": 20,
                    "timestamp_ms": 2_000.0,
                    "embedding": np.array([0.99, 0.03], dtype=np.float32),
                    "embedding_norm": 19.0,
                    "face_png": face_bytes,
                    "face_sha256": hosted.hashlib.sha256(face_bytes).hexdigest(),
                    "quality": {},
                },
            ],
        },
    )
    monkeypatch.setattr(
        hosted,
        "delete_candidate_profile",
        lambda path, encounter: deleted.append((Path(path), encounter)) or 2,
    )
    def retain_review(_path, publication):
        calls.append("retain_review")
        publications.append(publication)
    monkeypatch.setattr(hosted, "record_source_confirmations", retain_review)
    monkeypatch.setattr(
        hosted,
        "_upload_signed_bytes",
        lambda url, payload, content_type: uploads.append((url, payload, content_type)),
    )
    monkeypatch.setattr(
        hosted,
        "default_enrollment_config",
        lambda _runtime: SimpleNamespace(
            model=SimpleNamespace(adaface_model_path=None),
        ),
    )

    class Client:
        published = None

        def query(self, path, args):
            assert path == "identitySync:listForWorker"
            calls.append("check_existing" if self.published is None else "recover_publication")
            return [] if self.published is None else [self.published]

        def mutation(self, path, args):
            if path == "enrollment:createSession":
                calls.append("create")
                assert args["studentId"] == "alice"
                assert args["targetCount"] == 2
                return {"sessionId": "session-promote"}
            if path == "enrollment:markFramesUploaded":
                calls.append("mark_uploaded")
                assert len(args["frames"]) == 2
                return None
            if path == "enrollment:claimUploadedSessionForWorker":
                calls.append("claim")
                return {"claimed": True, "status": "processing"}
            if path == "enrollment:renewProcessingClaimForWorker":
                calls.append("renew")
                return {"renewed": True, "status": "processing"}
            if path == "identitySync:replaceForWorker":
                calls.append("replace")
                assert args["sessionCompletion"]["sessionId"] == "session-promote"
                assert len(args["sessionCompletion"]["processingClaimId"]) >= 16
                assert args["embeddingBackend"] == backend
                assert args["label"] == "alice"
                assert len(args["embeddings"]) == 2
                provenance = args["embeddingProvenance"]
                assert all(item["sourceSessionId"] == "session-promote" for item in provenance)
                assert all(item["sourceMediaManifestHash"] == source_hash for item in provenance)
                assert [item["sourceObjectKey"] for item in provenance] == [
                    "enrollment/session-promote/000.png",
                    "enrollment/session-promote/001.png",
                ]
                self.published = dict(args)
                if publication_reply_lost:
                    raise TimeoutError("publication committed but its response was lost")
                return None
            raise AssertionError(path)

        def action(self, path, args):
            if path == "r2:createFrameUploadUrls":
                calls.append("plan")
                assert [item["contentType"] for item in args["frames"]] == [
                    "image/png",
                    "image/png",
                ]
                return {
                    "uploads": [
                        {
                            "objectKey": "enrollment/session-promote/000.png",
                            "url": "https://upload/0",
                            "contentType": "image/png",
                        },
                        {
                            "objectKey": "enrollment/session-promote/001.png",
                            "url": "https://upload/1",
                            "contentType": "image/png",
                        },
                    ],
                }
            if path == "r2:verifySourceMediaForWorker":
                calls.append("verify")
                return {
                    "sourceMediaState": "verified",
                    "sourceMediaManifestHash": source_hash,
                    "missingCount": 0,
                    "corruptCount": 0,
                }
            raise AssertionError(path)

    live_store = EnrollmentStore([], embedding_backend=backend)
    staged_store = EnrollmentStore([], embedding_backend=backend)
    registry = EnrollmentRegistry({backend: live_store})

    def save_local() -> None:
        calls.append("local_save")
        if local_save_fails:
            raise OSError("simulated local registry write failure")

    runtime = SimpleNamespace(
        _embedder_proxy=SimpleNamespace(backend_id=backend),
        enrollment_lock=threading.RLock(),
        enrollment_registry=registry,
        registry_path=tmp_path / "registry.json",
        store_for_config=lambda _config: staged_store,
        _save_enrollment_registry_locked=save_local,
        discard_staged_enrollment_store=lambda: calls.append("discard"),
    )
    sync = HostedEnrollmentSync(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="token",
    )
    sync.client = Client()

    result = sync.promote_candidate_profile(
        tmp_path / "candidate.sqlite3",
        "enc-1",
        "alice",
    )

    assert result == {
        "promoted": True,
        "label": "alice",
        "session_id": "session-promote",
        "source_faces": 2,
        "candidate_captures_removed": 2,
    }
    assert sorted(uploads) == [
        ("https://upload/0", face_bytes, "image/png"),
        ("https://upload/1", face_bytes, "image/png"),
    ]
    assert deleted == [(tmp_path / "candidate.sqlite3", "enc-1")]
    assert publications == [{
        "backend_id": backend, "source_session_id": "session-promote",
        "source_media_manifest_hash": source_hash,
        "reviewed_source_sha256s": [hosted.hashlib.sha256(face_bytes).hexdigest(), "d" * 64],
    }]
    expected_calls = [
        "check_existing",
        "create",
        "plan",
        "mark_uploaded",
        "claim",
        "verify",
        "retain_review",
        "replace",
    ]
    if publication_reply_lost:
        expected_calls.append("recover_publication")
    expected_calls.append("local_save")
    if local_save_fails:
        expected_calls.append("discard")
    assert calls == expected_calls

    monkeypatch.setattr(hosted, "sync_enrollment_identities", lambda *_args: calls.append("converge"))
    recovered = sync.promote_candidate_profile(tmp_path / "candidate.sqlite3", "enc-1", "alice")
    assert recovered["promoted"] is True
    assert recovered["session_id"] == "session-promote"
    assert publications[1] == publications[0]
    assert calls[-3:] == ["recover_publication", "converge", "retain_review"]


def test_candidate_promotion_applies_roles_atomically_and_skips_reactive_worker_reclaim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = "adaface-test-rgb-v1"
    source_hash = "e" * 64
    face_bytes = b"exact-native-face"
    role_calls: list[dict] = []

    monkeypatch.setattr(
        hosted,
        "candidate_profile_export",
        lambda _path, _encounter: {
            "profile_id": "profile-test",
            "encounter_ids": ["enc-1", "enc-2"],
            "backend_id": backend,
            "embedding_dim": 2,
            "reviewed_source_sha256s": [hosted.hashlib.sha256(face_bytes).hexdigest(), "f" * 64],
            "samples": [
                {
                    "capture_id": "capture-1",
                    "encounter_id": "enc-1",
                    "track_id": 1,
                    "frame_index": 10,
                    "timestamp_ms": 1_000.0,
                    "embedding": np.array([1.0, 0.0], dtype=np.float32),
                    "embedding_norm": 20.0,
                    "face_png": face_bytes,
                    "face_sha256": hosted.hashlib.sha256(face_bytes).hexdigest(),
                    "quality": {},
                },
                {
                    "capture_id": "capture-2",
                    "encounter_id": "enc-2",
                    "track_id": 2,
                    "frame_index": 20,
                    "timestamp_ms": 2_000.0,
                    "embedding": np.array([0.99, 0.03], dtype=np.float32),
                    "embedding_norm": 19.0,
                    "face_png": face_bytes,
                    "face_sha256": hosted.hashlib.sha256(face_bytes).hexdigest(),
                    "quality": {},
                },
            ],
        },
    )
    monkeypatch.setattr(hosted, "delete_candidate_profile", lambda *_args, **_kwargs: 2)
    monkeypatch.setattr(hosted, "record_source_confirmations", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(hosted, "_upload_signed_bytes", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        hosted,
        "default_enrollment_config",
        lambda _runtime: SimpleNamespace(model=SimpleNamespace(adaface_model_path=None)),
    )

    class Client:
        def query(self, path, args):
            assert path == "identitySync:listForWorker"
            return []

        def mutation(self, path, args):
            if path == "enrollment:createSession":
                return {"sessionId": "session-role-promote"}
            if path == "enrollment:markFramesUploaded":
                return None
            if path == "enrollment:claimUploadedSessionForWorker":
                return {"claimed": True, "status": "processing"}
            if path == "identitySync:replaceForWorker":
                return None
            if path == "identitySync:setRolesForWorker":
                role_calls.append(dict(args))
                return None
            raise AssertionError(path)

        def action(self, path, args):
            if path == "r2:createFrameUploadUrls":
                return {
                    "uploads": [
                        {"objectKey": f"enrollment/session-role-promote/00{i}.png", "url": f"https://upload/{i}", "contentType": "image/png"}
                        for i in range(2)
                    ]
                }
            if path == "r2:verifySourceMediaForWorker":
                return {"sourceMediaState": "verified", "sourceMediaManifestHash": source_hash, "missingCount": 0, "corruptCount": 0}
            raise AssertionError(path)

    staged_store = EnrollmentStore([], embedding_backend=backend)
    live_store = EnrollmentStore([], embedding_backend=backend)
    registry = EnrollmentRegistry({backend: live_store})
    runtime = SimpleNamespace(
        _embedder_proxy=SimpleNamespace(backend_id=backend),
        inference_admission_lock=threading.RLock(),
        enrollment_lock=threading.RLock(),
        enrollment_registry=registry,
        registry_path=tmp_path / "registry.json",
        store_for_config=lambda _config: staged_store,
        _save_enrollment_registry_locked=lambda: None,
        discard_staged_enrollment_store=lambda: None,
    )
    sync = HostedEnrollmentSync(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="token",
    )
    sync.client = Client()

    result = sync.promote_candidate_profile(
        tmp_path / "candidate.sqlite3",
        "enc-1",
        "alice",
        roles=["student"],
    )

    assert result["roles"] == ["student"]
    assert len(role_calls) == 1
    assert role_calls[0]["roles"] == ["student"]
    assert next(r for r in staged_store.records if r.label == "alice").roles == ("student",)
    # Reactive worker ignores self-promoted sessions without making a wasted claim call.
    assert sync._process_subscribed_sessions([{"_id": "session-role-promote"}]) == 0


def test_naming_cannot_ignore_an_explicit_source_snapshot_without_member_ids(tmp_path, monkeypatch) -> None:
    def export(_path, _encounter, *, capture_ids):
        assert capture_ids == ["selected-source"]
        raise ValueError("naming requires at least two distinct usable source faces")
    monkeypatch.setattr(hosted, "candidate_profile_export", export)
    sync = HostedEnrollmentSync(runtime=SimpleNamespace(), convex_url="https://example.convex.cloud", worker_token="token")
    with pytest.raises(ValueError, match="at least two distinct"):
        sync.promote_candidate_profile(tmp_path / "faces.sqlite3", "encounter", "fixture", capture_ids=["selected-source"])


def test_lifecycle_promotion_passes_the_registry_bound_snapshot_to_candidate_export(tmp_path, monkeypatch) -> None:
    registry = tmp_path / "enrollment_registry.json"

    def export(_path, _encounter, **options):
        assert options == {
            "confirmed_encounter_ids": ["encounter"],
            "capture_ids": ["one", "two"],
            "lifecycle_profile_id": "half:encounter",
            "registry_path": registry,
        }
        raise ValueError("checked lifecycle source")

    monkeypatch.setattr(hosted, "candidate_profile_export", export)
    sync = HostedEnrollmentSync(
        runtime=SimpleNamespace(registry_path=registry),
        convex_url="https://example.convex.cloud",
        worker_token="token",
    )
    with pytest.raises(ValueError, match="checked lifecycle source"):
        sync.promote_candidate_profile(
            tmp_path / "faces.sqlite3",
            "encounter",
            "fixture",
            confirmed_encounter_ids=["encounter"],
            capture_ids=["one", "two"],
            lifecycle_profile_id="half:encounter",
        )


def test_reviewed_known_person_confirms_sources_without_replacing_enrollment(tmp_path, monkeypatch) -> None:
    backend = "test-rgb"
    existing = {"label": "alice", "enabled": True, "embeddingKeys": ["existing-reference"],
                "modelManifest": {"sourceMediaManifestHash": "a" * 64},
                "embeddingProvenance": [{"role": "sample", "sourceSessionId": "guided-session",
                    "sourceMediaManifestHash": "a" * 64, "sourceSha256": "b" * 64, "sourceObjectKey": "guided.png"}]}
    monkeypatch.setattr(hosted, "candidate_profile_export", lambda *_args, **_kwargs: {
        "backend_id": backend, "reviewed_source_sha256s": ["c" * 64, "d" * 64],
        "samples": [{"embedding": np.array([1., 0.]), "face_sha256": "c" * 64},
                    {"embedding": np.array([.99, .01]), "face_sha256": "d" * 64}],
    })
    receipts = []
    removed = []
    monkeypatch.setattr(hosted, "record_source_confirmations", lambda _path, receipt: receipts.append(receipt))
    monkeypatch.setattr(hosted, "delete_candidate_profile", lambda _path, _encounter, **kwargs: removed.append(kwargs) or 2)
    sync = HostedEnrollmentSync(runtime=SimpleNamespace(_embedder_proxy=SimpleNamespace(backend_id=backend)),
                                convex_url="https://example.convex.cloud", worker_token="token")
    sync.client = SimpleNamespace(query=lambda *_args: [existing])  # Any mutation/upload/sync would fail.
    result = sync.promote_candidate_profile(tmp_path / "faces.sqlite3", "encounter", "alice",
                                          confirmed_encounter_ids=["encounter"], capture_ids=["one", "two"])
    assert result["already_enrolled"] is True
    assert result["candidate_captures_removed"] == 2
    assert removed == [{"confirmed_encounter_ids": ["encounter"]}]
    assert receipts == [{"backend_id": backend, "source_session_id": "guided-session",
                         "source_media_manifest_hash": "a" * 64, "reviewed_source_sha256s": ["c" * 64, "d" * 64]}]
    with pytest.raises(ValueError, match="already exists"):
        sync.promote_candidate_profile(tmp_path / "faces.sqlite3", "encounter", "alice")


def test_reactive_puller_waits_for_subscription_updates_instead_of_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subscribed: list[tuple[str, dict[str, object]]] = []
    subscriptions_ready = threading.Event()
    synced = threading.Event()

    class Subscription:
        def __init__(self, initial):
            self.initial = initial
            self.sent = False
            self.closed = threading.Event()

        def __iter__(self):
            pytest.fail("reactive worker must use the non-blocking async iterator")

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.sent:
                self.sent = True
                return self.initial
            while not self.closed.is_set():
                await asyncio.sleep(0.01)
            raise StopAsyncIteration

        def unsubscribe(self):
            self.closed.set()

    class ReactiveClient:
        def subscribe(self, path, args):
            subscribed.append((path, args))
            if len(subscribed) == 2:
                subscriptions_ready.set()
            initial = {"identities": [], "deletions": []} if path.startswith("identitySync:") else []
            return Subscription(initial)

    class HttpClient:
        def mutation(self, path, _args):
            assert path == "enrollment:recoverExpiredProcessingClaimsForWorker"
            return {"recovered": 0}

    def fake_sync(*_args, cloud_snapshot=None, **_kwargs):
        assert cloud_snapshot == {"identities": [], "deletions": []}
        synced.set()
        return 0

    monkeypatch.setattr(hosted, "sync_enrollment_identities", fake_sync)
    sync = HostedEnrollmentSync(
        runtime=SimpleNamespace(inference_admission_lock=threading.RLock()),
        convex_url="https://example.convex.cloud",
        worker_token="token",
        subscription_client_factory=lambda _url: ReactiveClient(),
    )
    sync.client = HttpClient()

    sync.start()
    assert synced.wait(1.0)
    assert subscriptions_ready.wait(1.0)
    sync.stop()

    assert {path for path, _args in subscribed} == {
        "enrollment:listUploadedSessionsForWorker",
        "identitySync:snapshotForWorker",
    }
    queue_args = next(args for path, args in subscribed if path.startswith("enrollment:"))
    assert queue_args == {"limit": 3, "workerToken": "token"}
    assert sync.snapshot()["running"] is False


def test_watcher_shutdown_uses_one_shared_grace_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    observed: list[float] = []

    class Thread:
        def join(self, timeout: float | None = None) -> None:
            value = 0.0 if timeout is None else float(timeout)
            observed.append(value)
            now[0] += value

    sync = HostedEnrollmentSync(
        runtime=SimpleNamespace(),
        convex_url="https://example.convex.cloud",
        worker_token="token",
    )
    sync._watch_threads = [Thread(), Thread()]  # type: ignore[list-item]
    monkeypatch.setattr(sync, "_unsubscribe_all", lambda: None)
    monkeypatch.setattr(hosted.time, "monotonic", lambda: now[0])

    sync._join_watchers(timeout=2.0)

    assert observed == pytest.approx([2.0, 0.0])
    assert sync._watch_threads == []


def test_manual_retry_forces_recovery_of_a_stuck_processing_session() -> None:
    captured: dict[str, object] = {}

    class Client:
        def mutation(self, path, args):
            captured["path"] = path
            captured["args"] = args

    sync = HostedEnrollmentSync(
        runtime=SimpleNamespace(),
        convex_url="https://example.convex.cloud",
        worker_token="token",
    )
    sync.client = Client()

    sync.retry_session("session-1")

    assert captured == {
        "path": "enrollment:retrySessionForWorker",
        "args": {
            "sessionId": "session-1",
            "force": True,
            "workerToken": "token",
        },
    }


def test_cloud_identity_state_converges_to_local_matcher() -> None:
    backend = "adaface-test"
    embedding = np.array([1.0, 0.0], dtype=np.float32)
    store = EnrollmentStore([], embedding_backend=backend)
    store.add("alice", [embedding], backend)
    registry = EnrollmentRegistry({backend: store})
    cloud_identity = {
        "embeddingBackend": backend,
        "enabled": False,
        "role": "teacher",
        **_identity_payload("alice", [embedding]),
    }
    saves: list[bool] = []

    class Client:
        def query(self, path, _args):
            assert path == "identitySync:snapshotForWorker"
            return {"identities": [cloud_identity], "deletions": []}

        def mutation(self, path, _args):
            raise AssertionError(f"unexpected mutation: {path}")

    runtime = SimpleNamespace(
        enrollment_lock=threading.RLock(),
        enrollment_registry=registry,
        _reload_enrollment_registry_if_changed_locked=lambda: False,
        _save_enrollment_registry_locked=lambda: saves.append(True),
    )

    changed = hosted.sync_enrollment_identities(Client(), runtime, "token")

    assert changed == 1
    assert store.identity_states() == [{
        "label": "alice",
        "enabled": False,
        "role": "teacher",
        "roles": ["teacher"],
        "embedding_count": 1,
    }]
    assert saves == [True]


def test_identity_controls_update_cloud_before_local_state() -> None:
    calls: list[tuple[str, object]] = []

    class Client:
        def mutation(self, path, args):
            calls.append(("cloud", (path, args)))
            return {"changed": True}

    runtime = SimpleNamespace(
        set_active_enrollment_enabled=lambda label, enabled, backend: (
            calls.append(("local", (backend, label, enabled))) or True
        ),
        set_active_enrollment_role=lambda label, role, backend: (
            calls.append(("local", (backend, label, role))) or True
        ),
        set_active_enrollment_roles=lambda label, roles, backend: (
            calls.append(("local", (backend, label, roles))) or True
        ),
    )
    sync = HostedEnrollmentSync(
        runtime=runtime,
        convex_url="https://example.convex.cloud",
        worker_token="token",
    )
    sync.client = Client()

    sync.set_identity_enabled("adaface-test", "alice", False)
    sync.set_identity_role("adaface-test", "alice", "teacher")
    sync.set_identity_roles("adaface-test", "alice", ["admin", "student"])

    assert calls == [
        (
            "cloud",
            (
                "identitySync:setEnabledForWorker",
                {
                    "embeddingBackend": "adaface-test",
                    "label": "alice",
                    "enabled": False,
                    "workerToken": "token",
                },
            ),
        ),
        ("local", ("adaface-test", "alice", False)),
        (
            "cloud",
            (
                "identitySync:setRoleForWorker",
                {
                    "embeddingBackend": "adaface-test",
                    "label": "alice",
                    "role": "teacher",
                    "workerToken": "token",
                },
            ),
        ),
        ("local", ("adaface-test", "alice", "teacher")),
        (
            "cloud",
            (
                "identitySync:setRolesForWorker",
                {
                    "embeddingBackend": "adaface-test",
                    "label": "alice",
                    "roles": ["student", "admin"],
                    "workerToken": "token",
                },
            ),
        ),
        ("local", ("adaface-test", "alice", ["student", "admin"])),
    ]


def test_subprocess_convex_client_streams_updates_and_unsubscribes_cleanly() -> None:
    import asyncio
    from pipeline.recognition.hosted_enrollment import (
        HostedEnrollmentTransportError,
        _SubprocessConvexClient,
    )

    stream_script = (
        "import json, sys, time; "
        "spec = json.loads(sys.stdin.read()); "
        "print(json.dumps({'value': {'path': spec['path'], 'token': spec['args']['workerToken']}}), flush=True); "
        "time.sleep(30)"
    )
    client = _SubprocessConvexClient("https://example.convex.cloud", script=stream_script)
    sub = client.subscribe("enrollment:listUploadedSessionsForWorker", {"workerToken": "secret"})

    async def _read_one():
        async for item in sub:
            return item
        return None

    first = asyncio.run(_read_one())
    assert first == {
        "path": "enrollment:listUploadedSessionsForWorker",
        "token": "secret",
    }
    sub.unsubscribe()
    assert sub._proc.poll() is not None

    error_script = (
        "import json, sys; "
        "sys.stdin.read(); "
        "print(json.dumps({'error': 'boom'}), flush=True); "
        "sys.exit(1)"
    )
    err_client = _SubprocessConvexClient("https://example.convex.cloud", script=error_script)
    err_sub = err_client.subscribe("identitySync:snapshotForWorker", {})
    with pytest.raises(HostedEnrollmentTransportError, match="boom"):
        asyncio.run(err_sub.__anext__())
    err_sub.unsubscribe()

    bad_json_script = "import sys; sys.stdin.read(); print('not-json', flush=True)"
    bad_client = _SubprocessConvexClient("https://example.convex.cloud", script=bad_json_script)
    bad_sub = bad_client.subscribe("identitySync:snapshotForWorker", {})
    with pytest.raises(HostedEnrollmentTransportError, match="Malformed"):
        asyncio.run(bad_sub.__anext__())
    assert bad_sub._proc.poll() is not None
