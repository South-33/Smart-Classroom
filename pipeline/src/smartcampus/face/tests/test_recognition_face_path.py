from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import smartcampus.face.pose_face_crop as pose_face_crop
from smartcampus.face.anti_spoof import AntiSpoofResult
from smartcampus.face.adaface_embedder import _FaceDetection
from smartcampus.face.pose_face_crop import PoseFaceCalibration, PoseKeypointFaceEmbedder
from smartcampus.config import AntiSpoofPolicy, default_app_config
from smartcampus.runtime.recognition import RecognitionPipeline
from smartcampus.face.face_quality import FaceQualityResult
from smartcampus.face.identity import EnrollmentStore
from smartcampus.types import FaceObservation, MatchResult, PersonTrack


def _pose_points(*, face: bool = True) -> tuple[tuple[float, float, float], ...]:
    points = np.zeros((17, 3), dtype=np.float32)
    points[5] = (235.0, 420.0, 0.95)
    points[6] = (405.0, 420.0, 0.95)
    points[11] = (270.0, 620.0, 0.95)
    points[12] = (370.0, 620.0, 0.95)
    if face:
        points[0] = (320.0, 220.0, 0.95)
        points[1] = (285.0, 205.0, 0.95)
        points[2] = (355.0, 205.0, 0.95)
    return tuple(tuple(float(value) for value in point) for point in points)


def _detection(*, bbox: tuple[int, int, int, int]) -> _FaceDetection:
    landmarks = np.asarray(
        [
            [bbox[0] + 25.0, bbox[1] + 28.0],
            [bbox[0] + 75.0, bbox[1] + 28.0],
            [bbox[0] + 50.0, bbox[1] + 52.0],
            [bbox[0] + 32.0, bbox[1] + 82.0],
            [bbox[0] + 68.0, bbox[1] + 82.0],
        ],
        dtype=np.float32,
    )
    return _FaceDetection(
        bbox=bbox,
        confidence=0.95,
        blur_score=50.0,
        brightness_score=120.0,
        crop=np.full((120, 120, 3), 128, dtype=np.uint8),
        aligned=np.full((112, 112, 3), 128, dtype=np.uint8),
        pose=None,
        landmarks=landmarks,
    )


def _observation() -> FaceObservation:
    return FaceObservation(
        embedding=np.asarray([1.0], dtype=np.float32),
        confidence=0.95,
        bbox=(20, 20, 120, 120),
        blur_score=50.0,
        brightness_score=120.0,
        crop=np.full((100, 100, 3), 128, dtype=np.uint8),
    )


class _SourceEmbedder:
    face_config = default_app_config().face
    backend_id = "test-adaface"

    def __init__(self, detection: _FaceDetection) -> None:
        self.detection = detection
        self.detect_calls = 0

    def detect_best(self, _crop):
        self.detect_calls += 1
        return self.detection, None


def _track(*, face: bool = True) -> PersonTrack:
    return PersonTrack(
        track_id=7,
        bbox=(190, 150, 450, 650),
        confidence=0.9,
        class_id=0,
        class_name="person",
        pose_keypoints=_pose_points(face=face),
    )


def test_hybrid_uses_pose_candidate_without_running_scrfd(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(260, 180, 380, 320)))
    pose_detection = _detection(bbox=(260, 180, 380, 320))
    monkeypatch.setattr(
        pose_face_crop,
        "pose_face_detection",
        lambda *_args, **_kwargs: (pose_detection, None),
    )
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="hybrid",
        calibration=PoseFaceCalibration(),
    )

    detection, _offset, rejection = embedder.detect_best_for_track(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        _track(),
    )

    assert detection is pose_detection
    assert rejection is None
    assert source.detect_calls == 0
    assert embedder.last_selected_path == "pose"
    assert embedder.scrfd_fallbacks == 0


def test_hybrid_falls_back_to_scrfd_when_pose_geometry_is_unavailable(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    monkeypatch.setattr(
        pose_face_crop,
        "pose_face_detection",
        lambda *_args, **_kwargs: (None, "Pose calibration unavailable"),
    )
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="hybrid",
        calibration=PoseFaceCalibration(),
    )

    detection, offset, rejection = embedder.detect_best_for_track(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        _track(),
    )

    assert detection is source.detection
    assert offset == (190, 150)
    assert rejection is None
    assert source.detect_calls == 1
    assert embedder.scrfd_fallbacks == 1
    assert embedder.last_selected_path == "scrfd"
    assert embedder.last_fallback_reason == "Pose calibration unavailable"


def test_hybrid_owns_pose_geometry_without_legacy_pre_gate() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="hybrid",
        calibration=PoseFaceCalibration(),
    )
    config = default_app_config()
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)

    prepared = pipeline.prepare(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        [_track(face=False)],
        frame_index=1,
        timestamp_ms=33.0,
    )

    assert prepared.candidates == []
    assert embedder.pose_attempts == 1
    assert source.detect_calls == 1


def test_hybrid_retries_scrfd_after_pose_quality_rejection(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pose_detection = _detection(bbox=(260, 180, 380, 320))
    monkeypatch.setattr(
        pose_face_crop,
        "pose_face_detection",
        lambda *_args, **_kwargs: (pose_detection, None),
    )
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="hybrid",
        calibration=PoseFaceCalibration(),
    )
    config = default_app_config()
    config.model.yolo_task = "pose"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    quality_results = iter(
        [
            FaceQualityResult(False, False, 0.2, ["blurry"]),
            FaceQualityResult(True, True, 0.9, []),
        ]
    )
    pipeline.quality_gate = SimpleNamespace(evaluate=lambda **_kwargs: next(quality_results))

    prepared = pipeline.prepare(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        [_track()],
        frame_index=1,
        timestamp_ms=33.0,
    )

    assert len(prepared.candidates) == 1
    assert prepared.candidates[0].detection is source.detection
    assert source.detect_calls == 1
    assert embedder.fallback_quality_recovered == 1
    assert prepared.face_path_metrics["scrfd_fallbacks"] == 1.0
    assert prepared.face_path_metrics["scrfd_fallback_recovered"] == 1.0


def test_hybrid_retries_scrfd_on_next_check_after_weak_pose_identity_match(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pose_detection = _detection(bbox=(260, 180, 380, 320))
    monkeypatch.setattr(
        pose_face_crop,
        "pose_face_detection",
        lambda *_args, **_kwargs: (pose_detection, None),
    )
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="hybrid",
        calibration=PoseFaceCalibration(),
    )
    config = default_app_config()
    config.model.yolo_task = "pose"
    config.face.face_check_interval = 3
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Known",
            best_score=0.49,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label=None,
            is_known=False,
            status="below_threshold",
        )
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    first = pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    assert len(first.candidates) == 1
    assert first.candidates[0].selected_path == "pose"
    pipeline.resolve(first, [_observation()])
    assert pipeline.states[7].force_scrfd_next_check is True

    assert pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=66.0).candidates == []
    assert pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=99.0).candidates == []
    recovered = pipeline.prepare(frame, [_track()], frame_index=4, timestamp_ms=132.0)

    assert len(recovered.candidates) == 1
    assert recovered.candidates[0].selected_path == "scrfd"
    assert recovered.candidates[0].detection is source.detection
    assert source.detect_calls == 1
    assert pipeline.states[7].force_scrfd_next_check is False
    assert embedder.last_fallback_reason == "Pose identity recovery after weak match"


def test_hybrid_strong_pose_identity_match_does_not_schedule_scrfd(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pose_detection = _detection(bbox=(260, 180, 380, 320))
    monkeypatch.setattr(
        pose_face_crop,
        "pose_face_detection",
        lambda *_args, **_kwargs: (pose_detection, None),
    )
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="hybrid",
        calibration=PoseFaceCalibration(),
    )
    config = default_app_config()
    config.model.yolo_task = "pose"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Known",
            best_score=0.8,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label="Known",
            is_known=True,
            status="accepted",
        )
    )

    prepared = pipeline.prepare(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        [_track()],
        frame_index=1,
        timestamp_ms=33.0,
    )
    pipeline.resolve(prepared, [_observation()])

    assert pipeline.states[7].force_scrfd_next_check is False
    assert source.detect_calls == 0


def test_pose_mode_does_not_retry_scrfd_after_pose_quality_rejection(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pose_detection = _detection(bbox=(260, 180, 380, 320))
    monkeypatch.setattr(
        pose_face_crop,
        "pose_face_detection",
        lambda *_args, **_kwargs: (pose_detection, None),
    )
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="pose",
        calibration=PoseFaceCalibration(),
    )
    config = default_app_config()
    config.model.yolo_task = "pose"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(False, False, 0.2, ["blurry"])
    )

    prepared = pipeline.prepare(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        [_track()],
        frame_index=1,
        timestamp_ms=33.0,
    )

    assert prepared.candidates == []
    assert source.detect_calls == 0
    assert prepared.face_path_metrics["scrfd_fallbacks"] == 0.0


def test_low_quality_face_retry_uses_fixed_cadence() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.face_check_interval = 3
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(False, False, 0.2, ["blurry"])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    for frame_index in range(1, 31):
        prepared = pipeline.prepare(
            frame,
            [_track()],
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.0,
        )
        assert prepared.candidates == []

    assert source.detect_calls == 10
    assert pipeline.states[7].face_checks == 0


def test_unmatched_face_retry_uses_fixed_cadence() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label=None,
            best_score=None,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label=None,
            is_known=False,
            status="no_enrollment",
        )
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    for frame_index in range(1, 31):
        prepared = pipeline.prepare(
            frame,
            [_track()],
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.0,
        )
        if prepared.candidates:
            pipeline.resolve(prepared, [_observation()])

    assert source.detect_calls == 10
    assert pipeline.states[7].face_checks == 10


def test_strong_match_progress_keeps_fast_identity_cadence() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.min_track_face_hits = 3
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Known",
            best_score=0.8,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label="Known",
            is_known=True,
            status="accepted",
        )
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    candidate_frames: list[int] = []

    for frame_index in range(1, 8):
        prepared = pipeline.prepare(
            frame,
            [_track()],
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.0,
        )
        if prepared.candidates:
            candidate_frames.append(frame_index)
            pipeline.resolve(prepared, [_observation()])

    assert candidate_frames == [1, 4, 7]
    assert pipeline.states[7].locked_label == "Known"


def test_pose_mode_harvests_only_tracks_with_pose_and_defers_adaface() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(
        source,
        mode="pose",
        calibration=PoseFaceCalibration(),
    )
    config = default_app_config()
    config.face.face_check_interval = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    tracks = [
        replace(_track(), track_id=7, bbox=(0, 100, 150, 650), pose_keypoints=None),
        replace(_track(), track_id=8),
    ]

    prepared = pipeline.prepare(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        tracks,
        frame_index=1,
        timestamp_ms=33.0,
    )

    assert prepared.candidates == []
    assert prepared.face_attempts == 0
    assert pipeline.pending_face_count() == 1
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.track.track_id == 8
    assert source.detect_calls == 0


def test_deferred_scrfd_copies_only_track_roi_and_skips_detector_in_hot_path() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.face.face_check_interval = 1
    pipeline = RecognitionPipeline(
        config,
        EnrollmentStore(),
        source,
        defer_face_search=True,
    )
    frame = np.full((720, 1280, 3), 77, dtype=np.uint8)

    prepared = pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)

    assert prepared.candidates == []
    assert source.detect_calls == 0
    assert pipeline.pending_face_search_count() == 1
    request = pipeline.pop_pending_face_search_request()
    assert request is not None
    assert request.offset == (190, 150)
    assert request.crop.shape[:2] == (360, 260)
    frame[150:510, 190:450] = 0
    assert int(request.crop[0, 0, 0]) == 77


def test_deferred_scrfd_result_flows_to_adaface_queue_with_full_frame_face_box() -> None:
    detection = _detection(bbox=(20, 20, 120, 120))
    source = _SourceEmbedder(detection)
    config = default_app_config()
    config.face.face_check_interval = 1
    pipeline = RecognitionPipeline(
        config,
        EnrollmentStore(),
        source,
        defer_face_search=True,
    )
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    request = pipeline.pop_pending_face_search_request()
    assert request is not None
    assert pipeline.resolve_face_search(request, detection, None) is True

    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.selected_path == "scrfd"
    assert candidate.detection is detection
    assert candidate.evidence.last_face_bbox == (210, 170, 310, 270)


def test_deferred_scrfd_result_uses_existing_pad_queue() -> None:
    detection = _detection(bbox=(20, 20, 120, 120))
    source = _SourceEmbedder(detection)
    config = default_app_config()
    config.face.face_check_interval = 1
    pipeline = RecognitionPipeline(
        config,
        EnrollmentStore(),
        source,
        anti_spoof_policy=AntiSpoofPolicy(
            enabled=True,
            mode="enforce",
            runtime="cpu",
            model_path="unused-in-policy-test.onnx",
        ),
        defer_face_search=True,
    )
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    request = pipeline.pop_pending_face_search_request()
    assert request is not None
    assert pipeline.resolve_face_search(request, detection, None) is True

    pad = pipeline.pop_pending_anti_spoof_candidate()
    assert pad is not None
    assert pad.pending.selected_path == "scrfd"
    assert pad.crop.shape[:2] == pipeline.anti_spoof_policy.input_size[::-1]
    assert pipeline.resolve_anti_spoof(
        pad,
        AntiSpoofResult(live_score=0.99, spoof_score=0.005, predicted_class=1),
    ) == "live"
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.selected_path == "scrfd"


def _anti_spoof_pipeline(*, mode: str) -> RecognitionPipeline:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source, mode="pose")
    config = default_app_config()
    config.face.face_check_interval = 1
    return RecognitionPipeline(
        config,
        EnrollmentStore(),
        embedder,
        anti_spoof_policy=AntiSpoofPolicy(
            enabled=True,
            mode=mode,
            runtime="cpu",
            model_path="unused-in-policy-test.onnx",
            retry_ms=150.0,
        ),
    )


def test_anti_spoof_one_strong_live_sample_approves_identity() -> None:
    pipeline = _anti_spoof_pipeline(mode="enforce")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    candidate = pipeline.pop_pending_anti_spoof_candidate()

    assert candidate is not None
    status = pipeline.resolve_anti_spoof(
        candidate,
        AntiSpoofResult(live_score=0.99, spoof_score=0.005, predicted_class=1),
    )
    assert status == "live"
    assert pipeline.states[7].pad_checks == 1
    assert pipeline.approved_face_count() == 1


def test_anti_spoof_enforce_requires_later_second_strong_spoof_sample() -> None:
    pipeline = _anti_spoof_pipeline(mode="enforce")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    first = pipeline.pop_pending_anti_spoof_candidate()
    assert first is not None
    assert pipeline.resolve_anti_spoof(
        first,
        AntiSpoofResult(live_score=0.001, spoof_score=0.998, predicted_class=0),
    ) == "suspicious"
    assert pipeline.approved_face_count() == 0

    # This observation is too soon to be independent confirmation and remains
    # pending instead of being sent to AdaFace.
    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=100.0)
    assert pipeline.pop_pending_anti_spoof_candidate() is None

    # A later observation must replace that too-early crop even when its face
    # opportunity score is no better, otherwise the retry window can deadlock.
    pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=250.0)
    second = pipeline.pop_pending_anti_spoof_candidate()
    assert second is not None
    assert second.pending.timestamp_ms == 250.0
    assert pipeline.resolve_anti_spoof(
        second,
        AntiSpoofResult(live_score=0.001, spoof_score=0.999, predicted_class=2),
    ) == "spoof"
    assert pipeline.states[7].pad_spoof_hits == 2
    assert pipeline.approved_face_count() == 0


def test_anti_spoof_shadow_continues_confirmation_after_identity_lock() -> None:
    pipeline = _anti_spoof_pipeline(mode="shadow")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    first = pipeline.pop_pending_anti_spoof_candidate()
    assert first is not None
    assert pipeline.resolve_anti_spoof(
        first,
        AntiSpoofResult(live_score=0.001, spoof_score=0.998, predicted_class=0),
    ) == "suspicious"
    assert pipeline.approved_face_count() == 1

    # Shadow PAD must keep collecting its second independent sample even if
    # normal AdaFace policy locks the track in the meantime.
    pipeline.states[7].locked_label = "Known"
    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=250.0)
    second = pipeline.pop_pending_anti_spoof_candidate()
    assert second is not None
    assert pipeline.resolve_anti_spoof(
        second,
        AntiSpoofResult(live_score=0.001, spoof_score=0.999, predicted_class=0),
    ) == "spoof"
    assert pipeline.states[7].pad_checks == 2


def test_saved_pose_face_survives_track_disappearance_until_adaface_runs() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source, mode="pose")
    config = default_app_config()
    config.face.face_check_interval = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    pipeline.prepare(frame, [], frame_index=2, timestamp_ms=66.0)

    assert pipeline.pending_face_count() == 1
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.track.track_id == 7


def test_side_by_side_overlap_keeps_hard_identities_when_association_is_clear() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    first = replace(_track(), track_id=144, bbox=(100, 100, 400, 700))
    second = replace(_track(), track_id=152, bbox=(500, 100, 800, 700))

    pipeline.prepare(
        frame,
        [first, second],
        frame_index=1,
        timestamp_ms=33.0,
        face_attempt_budget=0,
    )
    for track_id, label in ((144, "Alice"), (152, "Bob")):
        state = pipeline.states[track_id]
        state.locked_label = label
        state.locked_score = 0.9
        state.decision_status = "accepted"
        state.decision_label = label
        state.scores_by_label[label] = [0.9, 0.91, 0.92]

    first_overlap = replace(
        first,
        bbox=(100, 100, 400, 700),
        association_stage="high",
        association_cost=0.05,
        association_margin=0.32,
        association_reciprocal=True,
    )
    second_overlap = replace(
        second,
        bbox=(350, 100, 650, 700),
        association_stage="high",
        association_cost=0.06,
        association_margin=0.28,
        association_reciprocal=True,
    )

    overlapping = pipeline.prepare(
        frame,
        [first_overlap, second_overlap],
        frame_index=2,
        timestamp_ms=66.0,
        face_attempt_budget=0,
    )

    assert overlapping.labels[144] == "Alice"
    assert overlapping.labels[152] == "Bob"
    assert pipeline.states[144].locked_label == "Alice"
    assert pipeline.states[152].locked_label == "Bob"
    assert pipeline.states[144].association_ambiguous is False
    assert pipeline.states[152].association_ambiguous is False


def test_foreground_keeps_hard_identity_when_only_background_association_is_ambiguous() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    foreground = replace(_track(), track_id=21, bbox=(300, 80, 1050, 1060))
    background = replace(_track(), track_id=22, bbox=(1200, 430, 1380, 820))

    pipeline.prepare(
        frame,
        [foreground, background],
        frame_index=1,
        timestamp_ms=33.0,
        face_attempt_budget=0,
    )
    for track_id, label in ((21, "Foreground"), (22, "Background")):
        state = pipeline.states[track_id]
        state.locked_label = label
        state.locked_score = 0.9
        state.decision_status = "accepted"
        state.decision_label = label
        state.scores_by_label[label] = [0.88, 0.9, 0.92]

    foreground = replace(
        foreground,
        association_stage="high",
        association_cost=0.04,
        association_margin=0.42,
        association_reciprocal=True,
    )
    background = replace(
        background,
        bbox=(610, 430, 790, 820),
        association_stage="high",
        association_cost=0.18,
        association_margin=0.04,
        association_reciprocal=True,
    )

    prepared = pipeline.prepare(
        frame,
        [foreground, background],
        frame_index=2,
        timestamp_ms=66.0,
        face_attempt_budget=0,
    )

    assert {track.track_id for track in prepared.tracks} == {21, 22}
    assert prepared.labels[21] == "Foreground"
    assert pipeline.states[21].locked_label == "Foreground"
    assert pipeline.states[21].association_ambiguous is False
    assert prepared.labels[22].startswith("Unknown-")
    assert pipeline.states[22].locked_label is None
    assert pipeline.states[22].association_ambiguous is True


def test_genuine_ambiguous_crossing_fails_soft_and_does_not_restore_old_hard_names() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    first = replace(_track(), track_id=31, bbox=(500, 300, 800, 1000))
    second = replace(_track(), track_id=32, bbox=(900, 300, 1200, 1000))

    pipeline.prepare(
        frame,
        [first, second],
        frame_index=1,
        timestamp_ms=33.0,
        face_attempt_budget=0,
    )
    for track_id, label in ((31, "Alice"), (32, "Bob")):
        state = pipeline.states[track_id]
        state.locked_label = label
        state.locked_score = 0.9
        state.decision_status = "accepted"
        state.decision_label = label
        state.scores_by_label[label] = [0.9, 0.91, 0.92]

    first_cross = replace(
        first,
        bbox=(650, 300, 950, 1000),
        association_stage="high",
        association_cost=0.24,
        association_margin=0.03,
        association_reciprocal=True,
    )
    second_cross = replace(
        second,
        bbox=(760, 300, 1060, 1000),
        association_stage="high",
        association_cost=0.25,
        association_margin=0.02,
        association_reciprocal=True,
    )

    prepared = pipeline.prepare(
        frame,
        [first_cross, second_cross],
        frame_index=2,
        timestamp_ms=66.0,
        face_attempt_budget=0,
    )

    assert {track.track_id for track in prepared.tracks} == {31, 32}
    assert pipeline.states[31].locked_label is None
    assert pipeline.states[32].locked_label is None
    assert pipeline.states[31].association_ambiguous is True
    assert pipeline.states[32].association_ambiguous is True
    alice = pipeline.hard_identity("Alice")
    bob = pipeline.hard_identity("Bob")
    assert alice is not None and alice.current_track_id is None
    assert bob is not None and bob.current_track_id is None

    first_clear = replace(
        first_cross,
        bbox=(820, 300, 1120, 1000),
        association_cost=0.04,
        association_margin=0.45,
    )
    second_clear = replace(
        second_cross,
        bbox=(500, 300, 800, 1000),
        association_cost=0.05,
        association_margin=0.41,
    )
    after = pipeline.prepare(
        frame,
        [first_clear, second_clear],
        frame_index=3,
        timestamp_ms=99.0,
        face_attempt_budget=0,
    )

    assert after.labels[31].startswith("Unknown-")
    assert after.labels[32].startswith("Unknown-")
    assert pipeline.states[31].locked_label is None
    assert pipeline.states[32].locked_label is None
    assert pipeline.states[31].association_ambiguous is False
    assert pipeline.states[32].association_ambiguous is False
    assert pipeline.hard_identity("Alice").current_track_id is None
    assert pipeline.hard_identity("Bob").current_track_id is None
    assert "fresh face evidence after tracker ambiguity" in pipeline.states[31].decision_reason



def test_two_person_crossing_rebinds_only_provisional_labels_by_appearance() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.appearance_soft_recovery_enabled = True
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)

    alice_box = (240, 120, 480, 650)
    bob_box = (560, 120, 800, 650)

    def body_frame(
        bodies: tuple[
            tuple[tuple[int, int, int, int], tuple[tuple[int, int, int], ...]], ...
        ],
    ) -> np.ndarray:
        frame = np.zeros((720, 1080, 3), dtype=np.uint8)
        for bbox, colors in bodies:
            x1, y1, x2, y2 = bbox
            height = y2 - y1
            for index, color in enumerate(colors):
                band_top = y1 + index * height // len(colors)
                band_bottom = y1 + (index + 1) * height // len(colors)
                frame[band_top:band_bottom, x1:x2] = color
            for y in range(y1, y2, 16):
                stripe = frame[y : y + 3, x1:x2].astype(np.int16) + 25
                frame[y : y + 3, x1:x2] = np.clip(stripe, 0, 255).astype(np.uint8)
        return frame

    alice_appearance = ((20, 30, 220), (30, 180, 30), (180, 40, 40))
    bob_appearance = ((180, 180, 20), (180, 20, 180), (20, 180, 180))
    clear_frame = body_frame(
        ((alice_box, alice_appearance), (bob_box, bob_appearance))
    )
    alice_track = replace(
        _track(),
        track_id=31,
        bbox=alice_box,
        association_stage="high",
        association_cost=0.04,
        association_margin=0.45,
        association_reciprocal=True,
    )
    bob_track = replace(
        _track(),
        track_id=32,
        bbox=bob_box,
        association_stage="high",
        association_cost=0.04,
        association_margin=0.45,
        association_reciprocal=True,
    )

    pipeline.prepare(
        clear_frame,
        [alice_track, bob_track],
        frame_index=1,
        timestamp_ms=0.0,
        face_attempt_budget=0,
    )
    for track_id, label in ((31, "Alice"), (32, "Bob")):
        state = pipeline.states[track_id]
        state.locked_label = label
        state.locked_score = 0.92
        state.decision_status = "accepted"
        state.decision_label = label
    # Capture one clean face-backed body signature for each person before the
    # overlap. Body appearance is not allowed to create these source labels.
    pipeline.prepare(
        clear_frame,
        [alice_track, bob_track],
        frame_index=2,
        timestamp_ms=500.0,
        face_attempt_budget=0,
    )

    ambiguous_alice = replace(
        alice_track,
        bbox=(360, 120, 600, 650),
        association_cost=0.24,
        association_margin=0.03,
    )
    ambiguous_bob = replace(
        bob_track,
        bbox=(440, 120, 680, 650),
        association_cost=0.25,
        association_margin=0.02,
    )
    overlap_frame = body_frame(
        (
            (ambiguous_alice.bbox, alice_appearance),
            (ambiguous_bob.bbox, bob_appearance),
        )
    )
    ambiguous = pipeline.prepare(
        overlap_frame,
        [ambiguous_alice, ambiguous_bob],
        frame_index=3,
        timestamp_ms=1_000.0,
        face_attempt_budget=0,
    )
    assert all(label not in {"Alice", "Bob"} for label in ambiguous.labels.values())
    assert pipeline.states[31].locked_label is None
    assert pipeline.states[32].locked_label is None
    assert pipeline.hard_identity("Alice").current_track_id is None
    assert pipeline.hard_identity("Bob").current_track_id is None

    # After the crossing, raw SFSORT IDs follow the opposite physical bodies.
    # The cheap body cue may re-bind a soft label, but hard identity must stay
    # unlocalized until a fresh face observation confirms it.
    raw_31_box = (260, 120, 500, 650)
    raw_32_box = (540, 120, 780, 650)
    swapped_frame = body_frame(
        ((raw_31_box, bob_appearance), (raw_32_box, alice_appearance))
    )
    raw_31 = replace(
        ambiguous_alice,
        bbox=raw_31_box,
        association_cost=0.04,
        association_margin=0.45,
    )
    raw_32 = replace(
        ambiguous_bob,
        bbox=raw_32_box,
        association_cost=0.04,
        association_margin=0.45,
    )
    prepared = pipeline.prepare(
        swapped_frame,
        [raw_31, raw_32],
        frame_index=4,
        timestamp_ms=1_200.0,
        face_attempt_budget=0,
    )
    snapshots = {item.track_id: item for item in pipeline.resolve(prepared, [])}

    assert snapshots[31].is_known is False
    assert snapshots[32].is_known is False
    assert snapshots[31].appearance_identity_label == "Bob"
    assert snapshots[31].appearance_identity_status == "provisional"
    assert snapshots[31].appearance_identity_source_track_id == 32
    assert snapshots[32].appearance_identity_label == "Alice"
    assert snapshots[32].appearance_identity_status == "provisional"
    assert snapshots[32].appearance_identity_source_track_id == 31
    assert pipeline.hard_identity("Alice").current_track_id is None
    assert pipeline.hard_identity("Bob").current_track_id is None


def test_hard_identity_survives_occlusion_unlocalized_and_face_relocalizes_it() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.face_check_interval = 1
    config.face.min_track_face_hits = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    moving = replace(
        _track(),
        track_id=7,
        bbox=(150, 100, 380, 680),
        association_stage="high",
        association_cost=0.04,
        association_margin=0.40,
        association_reciprocal=True,
    )
    stationary = replace(
        _track(),
        track_id=8,
        bbox=(430, 120, 680, 690),
        association_stage="high",
        association_cost=0.03,
        association_margin=0.45,
        association_reciprocal=True,
    )
    pipeline.prepare(
        frame, [moving, stationary], frame_index=1, timestamp_ms=33.0, face_attempt_budget=0
    )
    state = pipeline.states[7]
    state.locked_label = "Alice"
    state.locked_score = 0.91
    state.decision_status = "accepted"
    state.decision_label = "Alice"

    ambiguous_moving = replace(
        moving,
        bbox=(330, 100, 560, 680),
        association_cost=0.22,
        association_margin=0.02,
    )
    overlapped = pipeline.prepare(
        frame,
        [ambiguous_moving, stationary],
        frame_index=2,
        timestamp_ms=66.0,
        face_attempt_budget=0,
    )

    assert all(label != "Alice" for label in overlapped.labels.values())
    assert pipeline.states[7].locked_label is None
    assert pipeline.states[8].locked_label is None
    lineage = pipeline.hard_identity("Alice")
    assert lineage is not None
    assert lineage.score == 0.91
    assert lineage.current_track_id is None

    clear_again = replace(
        ambiguous_moving,
        bbox=(560, 100, 790, 680),
        association_cost=0.04,
        association_margin=0.42,
    )
    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Alice",
            best_score=0.92,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label="Alice",
            is_known=True,
            status="accepted",
        )
    )
    prepared = pipeline.prepare(
        frame, [clear_again, stationary], frame_index=3, timestamp_ms=99.0
    )
    candidates = [candidate for candidate in prepared.candidates if candidate.track.track_id == 7]
    assert len(candidates) == 1
    pipeline.resolve_candidate(candidates[0], _observation())

    assert pipeline.states[7].locked_label == "Alice"
    assert pipeline.hard_identity("Alice").current_track_id == 7
    assert pipeline.states[8].locked_label is None


def test_same_track_stationary_person_can_recover_soft_identity_after_occlusion() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.appearance_soft_recovery_enabled = True
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bbox = (190, 150, 450, 650)
    frame[150:650, 190:450] = (20, 160, 220)
    for y in range(160, 640, 24):
        frame[y : y + 5, 190:450] = (45, 185, 245)

    clear = replace(
        _track(),
        bbox=bbox,
        association_stage="high",
        association_cost=0.04,
        association_margin=0.40,
        association_reciprocal=True,
    )
    pipeline.prepare(
        frame,
        [clear],
        frame_index=1,
        timestamp_ms=0.0,
        face_attempt_budget=0,
    )
    state = pipeline.states[7]
    state.locked_label = "Known"
    state.locked_score = 0.9
    state.decision_status = "accepted"
    state.decision_label = "Known"
    state.scores_by_label["Known"] = [0.9, 0.91, 0.92]
    pipeline.prepare(
        frame,
        [clear],
        frame_index=2,
        timestamp_ms=500.0,
        face_attempt_budget=0,
    )

    occluder = replace(
        _track(),
        track_id=8,
        # Intersects enough of track 7 to contaminate its body crop without
        # looking like a duplicate/nested detector box.
        bbox=(400, 100, 700, 700),
        association_stage="high",
        association_cost=0.03,
        association_margin=0.50,
        association_reciprocal=True,
    )
    ambiguous = replace(
        clear,
        association_cost=0.20,
        association_margin=0.02,
    )
    pipeline.prepare(
        frame,
        [ambiguous, occluder],
        frame_index=3,
        timestamp_ms=1_500.0,
        face_attempt_budget=0,
    )
    assert pipeline.states[7].locked_label is None
    assert pipeline.states[7].association_ambiguous is True

    # Association can become clear while the person is still visually
    # overlapped. Recovery is intentionally skipped on this contaminated
    # frame, but that must not consume the same-track recovery opportunity.
    pipeline.prepare(
        frame,
        [clear, occluder],
        frame_index=4,
        timestamp_ms=1_600.0,
        face_attempt_budget=0,
    )
    assert pipeline.states[7].association_ambiguous is False

    prepared = pipeline.prepare(
        frame,
        [clear],
        frame_index=5,
        timestamp_ms=1_800.0,
        face_attempt_budget=0,
    )
    snapshot = pipeline.resolve(prepared, [])[0]

    assert snapshot.is_known is False
    assert snapshot.appearance_identity_label == "Known"
    assert snapshot.appearance_identity_status == "provisional"
    assert snapshot.appearance_identity_source_track_id == 7
    assert snapshot.association_ambiguous is False
    assert snapshot.payload()["track_association"] == {
        "stage": "high",
        "cost": 0.04,
        "margin": 0.40,
        "reciprocal": True,
        "ambiguous": False,
    }


def test_locked_identity_is_rechecked_at_low_rate_and_can_be_revoked() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.locked_face_recheck_interval = 3
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(
        frame,
        [_track()],
        frame_index=1,
        timestamp_ms=33.0,
        face_attempt_budget=0,
    )
    state = pipeline.states[7]
    state.locked_label = "Known"
    state.locked_score = 0.9
    state.decision_status = "accepted"
    state.decision_label = "Known"
    state.scores_by_label["Known"] = [0.88, 0.9, 0.92]
    state.last_check_sequence = pipeline._sequence

    for frame_index in (2, 3):
        prepared = pipeline.prepare(
            frame,
            [_track()],
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.0,
        )
        assert prepared.candidates == []

    due = pipeline.prepare(
        frame,
        [_track()],
        frame_index=4,
        timestamp_ms=132.0,
    )
    assert len(due.candidates) == 1

    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Other",
            best_score=0.85,
            second_label="Known",
            second_score=0.1,
            score_margin=0.75,
            accepted_label="Other",
            is_known=True,
            status="accepted",
        )
    )
    pipeline.resolve(due, [_observation()])

    state = pipeline.states[7]
    assert state.locked_label is None
    assert state.last_check_sequence == -1
    assert state.decision_status == "unknown"
    assert "contradicted by Other" in state.decision_reason


def test_pose_mode_harvests_locked_identity_when_recheck_is_due() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source, mode="pose")
    config = default_app_config()
    config.face.locked_face_recheck_interval = 2
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    pipeline._pending_faces.clear()
    state = pipeline.states[7]
    state.locked_label = "Known"
    state.locked_score = 0.9
    state.decision_status = "accepted"
    state.decision_label = "Known"
    state.scores_by_label["Known"] = [0.88, 0.9, 0.92]
    state.last_check_sequence = pipeline._sequence

    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=66.0)
    assert pipeline.pending_face_count() == 0

    pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=99.0)
    assert pipeline.pending_face_count() == 1
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.track.track_id == 7


def test_new_tracker_id_does_not_inherit_retired_identity_by_position() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(
        frame,
        [_track()],
        frame_index=1,
        timestamp_ms=33.0,
        face_attempt_budget=0,
    )
    pipeline.states[7].locked_label = "Known"
    pipeline.states[7].locked_score = 0.9
    pipeline.prepare(frame, [], frame_index=2, timestamp_ms=66.0, face_attempt_budget=0)
    replacement = replace(_track(), track_id=8)
    prepared = pipeline.prepare(
        frame,
        [replacement],
        frame_index=3,
        timestamp_ms=99.0,
        face_attempt_budget=0,
    )

    assert pipeline.states[8].locked_label is None
    assert prepared.labels[8].startswith("Unknown-")


def test_new_tracker_id_can_show_soft_appearance_identity_without_hard_lock() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.appearance_soft_recovery_enabled = True
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[150:650, 190:450] = (20, 160, 220)
    for y in range(160, 640, 24):
        frame[y : y + 5, 190:450] = (45, 185, 245)

    pipeline.prepare(
        frame,
        [_track()],
        frame_index=1,
        timestamp_ms=33.0,
        face_attempt_budget=0,
    )
    pipeline.states[7].locked_label = "Known"
    pipeline.states[7].locked_score = 0.9
    pipeline.prepare(
        frame,
        [_track()],
        frame_index=2,
        timestamp_ms=66.0,
        face_attempt_budget=0,
    )
    pipeline.prepare(frame, [], frame_index=3, timestamp_ms=99.0, face_attempt_budget=0)

    replacement = replace(_track(), track_id=8)
    prepared = pipeline.prepare(
        frame,
        [replacement],
        frame_index=4,
        timestamp_ms=132.0,
        face_attempt_budget=0,
    )
    snapshot = pipeline.resolve(prepared, [])[0]

    assert pipeline.states[8].locked_label is None
    assert snapshot.is_known is False
    assert snapshot.label.startswith("Unknown-")
    assert snapshot.appearance_identity_label == "Known"
    assert snapshot.appearance_identity_status == "provisional"
    assert snapshot.appearance_recovery_source_track_ids == (7,)
    assert snapshot.payload()["appearance_recovery_candidate"] == {
        "source_track_ids": [7]
    }


def test_strong_face_match_replaces_wrong_soft_identity_before_hard_lock() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.appearance_soft_recovery_enabled = True
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[150:650, 190:450] = (20, 160, 220)
    for y in range(160, 640, 24):
        frame[y : y + 5, 190:450] = (45, 185, 245)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0, face_attempt_budget=0)
    pipeline.states[7].locked_label = "Wrong"
    pipeline.states[7].locked_score = 0.9
    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=66.0, face_attempt_budget=0)
    pipeline.prepare(frame, [], frame_index=3, timestamp_ms=99.0, face_attempt_budget=0)

    replacement = replace(_track(), track_id=8)
    pipeline.prepare(frame, [replacement], frame_index=4, timestamp_ms=132.0, face_attempt_budget=0)
    assert pipeline.appearance_identity.link(8, timestamp_ms=132.0) is not None

    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Right",
            best_score=0.85,
            second_label="Wrong",
            second_score=0.1,
            score_margin=0.75,
            accepted_label="Right",
            is_known=True,
            status="accepted",
        )
    )
    prepared = pipeline.prepare(frame, [replacement], frame_index=5, timestamp_ms=165.0)
    assert len(prepared.candidates) == 1
    snapshot = pipeline.resolve(prepared, [_observation()])[0]

    assert pipeline.states[8].locked_label is None
    assert pipeline.states[8].decision_label == "Right"
    assert snapshot.appearance_identity_label is None


def test_weak_face_match_revokes_soft_identity_but_ambiguous_match_does_not() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.appearance_soft_recovery_enabled = True
    config.face.face_check_interval = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[150:650, 190:450] = (20, 160, 220)
    for y in range(160, 640, 24):
        frame[y : y + 5, 190:450] = (45, 185, 245)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0, face_attempt_budget=0)
    pipeline.states[7].locked_label = "Known"
    pipeline.states[7].locked_score = 0.9
    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=66.0, face_attempt_budget=0)
    pipeline.prepare(frame, [], frame_index=3, timestamp_ms=99.0, face_attempt_budget=0)
    replacement = replace(_track(), track_id=8)
    pipeline.prepare(frame, [replacement], frame_index=4, timestamp_ms=132.0, face_attempt_budget=0)

    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Other",
            best_score=0.46,
            second_label="Known",
            second_score=0.43,
            score_margin=0.03,
            accepted_label=None,
            is_known=False,
            status="ambiguous",
        )
    )
    ambiguous = pipeline.prepare(frame, [replacement], frame_index=5, timestamp_ms=165.0)
    pipeline.resolve(ambiguous, [_observation()])
    assert pipeline.appearance_identity.link(8, timestamp_ms=165.0) is not None

    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Other",
            best_score=0.2,
            second_label="Known",
            second_score=0.19,
            score_margin=0.01,
            accepted_label=None,
            is_known=False,
            status="unknown",
        )
    )
    weak = pipeline.prepare(frame, [replacement], frame_index=6, timestamp_ms=198.0)
    pipeline.resolve(weak, [_observation()])
    assert pipeline.appearance_identity.link(8, timestamp_ms=198.0) is None


def test_one_enrolled_identity_cannot_hard_lock_two_clear_tracks() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.min_track_face_hits = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    first = replace(_track(), track_id=7, bbox=(100, 100, 300, 650))
    second = replace(_track(), track_id=8, bbox=(500, 100, 700, 650))

    pipeline.prepare(frame, [first, second], frame_index=1, timestamp_ms=33.0, face_attempt_budget=0)
    owner = pipeline.states[7]
    owner.locked_label = "Known"
    owner.locked_score = 0.9
    owner.decision_status = "accepted"
    owner.decision_label = "Known"
    owner.last_check_sequence = pipeline._sequence

    pipeline._matcher = SimpleNamespace(
        match=lambda *_args: MatchResult(
            best_label="Known",
            best_score=0.9,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label="Known",
            is_known=True,
            status="accepted",
        )
    )
    prepared = pipeline.prepare(frame, [first, second], frame_index=2, timestamp_ms=66.0)
    assert [candidate.track.track_id for candidate in prepared.candidates] == [8]
    pipeline.resolve(prepared, [_observation()])

    assert pipeline.states[7].locked_label == "Known"
    assert pipeline.states[8].locked_label is None
    assert "already localized" in pipeline.states[8].decision_reason


def test_face_attempt_budget_rotates_fairly_across_unlocked_tracks() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.face_check_interval = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    pipeline.quality_gate = SimpleNamespace(
        evaluate=lambda **_kwargs: FaceQualityResult(True, True, 0.9, [])
    )
    tracks = [
        replace(_track(), track_id=7, bbox=(0, 100, 200, 650)),
        replace(_track(), track_id=8, bbox=(250, 100, 450, 650)),
        replace(_track(), track_id=9, bbox=(500, 100, 700, 650)),
    ]
    attempted: list[int] = []

    for frame_index in range(1, 4):
        prepared = pipeline.prepare(
            np.zeros((720, 1280, 3), dtype=np.uint8),
            tracks,
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.0,
            face_attempt_budget=1,
        )
        assert prepared.face_attempts == 1
        assert len(prepared.candidates) == 1
        attempted.append(prepared.candidates[0].track.track_id)

    assert attempted == [7, 8, 9]
