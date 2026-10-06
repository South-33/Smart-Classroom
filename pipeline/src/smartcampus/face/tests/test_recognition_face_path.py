from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from smartcampus.face.anti_spoof import AntiSpoofResult
from smartcampus.face.adaface_embedder import _FaceDetection
from smartcampus.face.pose_face_crop import PoseFaceCalibration, PoseKeypointFaceEmbedder
from smartcampus.config import AntiSpoofPolicy, default_app_config
from smartcampus.runtime.recognition import RecognitionPipeline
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

    def detect_best_for_track(self, _frame, _track):
        self.detect_calls += 1
        return self.detection, (0, 0), None


def _track(*, face: bool = True) -> PersonTrack:
    return PersonTrack(
        track_id=7,
        bbox=(190, 150, 450, 650),
        confidence=0.9,
        class_id=0,
        class_name="person",
        pose_keypoints=_pose_points(face=face),
    )


def test_flat_pose_crops_reach_face_id_on_each_new_frame() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    for frame_index in range(1, 31):
        prepared = pipeline.prepare(
            frame,
            [_track()],
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.0,
        )
        assert len(prepared.candidates) == 1

    assert source.detect_calls == 30
    assert pipeline.states[7].face_checks == 30


def test_unmatched_faces_keep_trying_on_new_frames() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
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

    assert source.detect_calls == 30
    assert pipeline.states[7].face_checks == 30


def test_strong_match_progress_keeps_fast_identity_cadence() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.min_track_face_hits = 3
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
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

    assert candidate_frames == [1, 2, 3]
    assert pipeline.states[7].locked_label == "Known"


def test_pose_mode_harvests_only_tracks_with_pose_and_defers_adaface() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(
        source,
        calibration=PoseFaceCalibration(),
    )
    config = default_app_config()
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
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


def _anti_spoof_pipeline() -> RecognitionPipeline:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source)
    config = default_app_config()
    return RecognitionPipeline(
        config,
        EnrollmentStore(),
        embedder,
        anti_spoof_policy=AntiSpoofPolicy(
            enabled=True,
            runtime="cpu",
            model_path="unused-in-policy-test.onnx",
        ),
    )


def test_anti_spoof_one_strong_live_sample_approves_identity() -> None:
    pipeline = _anti_spoof_pipeline()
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


def test_each_face_crop_gets_pad_even_after_spoof_or_live_verdict() -> None:
    pipeline = _anti_spoof_pipeline()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    results = [
        AntiSpoofResult(live_score=0.001, spoof_score=0.998, predicted_class=0),
        AntiSpoofResult(live_score=0.99, spoof_score=0.005, predicted_class=1),
        AntiSpoofResult(live_score=0.8, spoof_score=0.2, predicted_class=1),
    ]
    for frame_index, (result, expected) in enumerate(zip(results, ["spoof", "live", "ambiguous"]), 1):
        pipeline.prepare(frame, [_track()], frame_index=frame_index, timestamp_ms=frame_index * 33.0)
        assert pipeline.approved_face_count() == 0
        candidate = pipeline.pop_pending_anti_spoof_candidate()
        assert candidate is not None
        assert candidate.pending.frame_index == frame_index
        assert pipeline.resolve_anti_spoof(candidate, result) == expected
        face = pipeline.pop_pending_candidate()
        assert (face is None) == (expected == "spoof")
        assert pipeline.states[7].pad_last_frame_index == frame_index
    assert pipeline.states[7].pad_checks == 3


def test_known_identity_recheck_still_requires_pad() -> None:
    pipeline = _anti_spoof_pipeline()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    state = pipeline.states[7]
    state.locked_label = "Alice"
    state.pad_status = "live"
    assert pipeline.pop_pending_anti_spoof_candidate() is not None
    assert pipeline.approved_face_count() == 0


def test_face_queue_status_does_not_keep_a_stale_crop_rejection() -> None:
    pipeline = _anti_spoof_pipeline()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bad = pipeline.prepare(frame, [_track(face=False)], frame_index=1, timestamp_ms=33.0)
    assert pipeline.resolve(bad, [])[0].face_rejection_reason is not None
    good = pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=66.0)
    snapshot = pipeline.resolve(good, [])[0]
    assert snapshot.face_rejection_reason is None
    assert snapshot.face_work_status == "waiting_pad"
    candidate = pipeline.pop_pending_anti_spoof_candidate()
    assert candidate is not None
    pipeline.resolve_anti_spoof(candidate, AntiSpoofResult(live_score=.99, spoof_score=.005, predicted_class=1))
    assert pipeline.resolve(good, [])[0].face_work_status == "waiting_id"


def test_saved_pose_face_survives_track_disappearance_until_adaface_runs() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source)
    config = default_app_config()
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    pipeline.prepare(frame, [], frame_index=2, timestamp_ms=66.0)

    assert pipeline.pending_face_count() == 1
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.track.track_id == 7


def test_late_saved_face_records_evidence_without_owning_an_expired_track() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.face.min_track_face_hits = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), PoseKeypointFaceEmbedder(source))
    pipeline._matcher = SimpleNamespace(match=lambda *_args: MatchResult(
        best_label="Known", best_score=.9, second_label=None, second_score=None,
        score_margin=None, accepted_label="Known", is_known=True, status="accepted",
    ))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    pipeline.prepare(frame, [], frame_index=2, timestamp_ms=66.0)
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    pipeline.resolve_candidate(candidate, _observation())
    assert candidate.evidence.locked_label == "Known"
    assert 7 not in pipeline.states
    assert pipeline.hard_identity("Known") is None

    pipeline.prepare(
        frame, [replace(_track(), track_id=8)], frame_index=3, timestamp_ms=99.0,
    )
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    pipeline.resolve_candidate(candidate, _observation())
    assert pipeline.hard_identity("Known").current_track_id == 8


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


def test_low_association_margin_does_not_revoke_owned_names() -> None:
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
    assert prepared.labels[22] == "Background"
    assert pipeline.states[22].locked_label == "Background"

    # A non-reciprocal match is diagnostic too; it is not a second tracker.
    background = replace(background, association_margin=-0.02, association_reciprocal=False)
    after = pipeline.prepare(frame, [foreground, background], frame_index=3,
                             timestamp_ms=99.0, face_attempt_budget=0)
    snapshot = {v.track_id: v for v in pipeline.resolve(after, [])}[22]
    assert snapshot.is_known and snapshot.label == "Background"
    assert snapshot.association_ambiguous  # Exposed without revoking identity.






def test_hard_identity_survives_occlusion_unlocalized_and_face_relocalizes_it() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.min_track_face_hits = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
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
        [stationary],  # The tracker expired the moving track.
        frame_index=2,
        timestamp_ms=66.0,
        face_attempt_budget=0,
    )

    assert all(label != "Alice" for label in overlapped.labels.values())
    assert 7 not in pipeline.states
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




def test_locked_identity_is_rechecked_at_low_rate_and_can_be_revoked() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = default_app_config()
    config.model.yolo_task = "detect"
    config.face.locked_face_recheck_interval = 3
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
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
    embedder = PoseKeypointFaceEmbedder(source)
    config = default_app_config()
    config.face.locked_face_recheck_interval = 2
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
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


def test_same_tracker_recovers_identity_until_tracker_expires_it() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(default_app_config(), EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0, face_attempt_budget=0)
    state = pipeline.states[7]
    state.locked_label = "Known"
    state.locked_score = 0.9
    pipeline.prepare(
        frame, [], frame_index=2, timestamp_ms=66.0, lost_track_ids=(7,), face_attempt_budget=0,
    )
    assert pipeline.states[7] is state
    recovered = pipeline.prepare(
        frame, [_track()], frame_index=3, timestamp_ms=99.0, face_attempt_budget=0,
    )
    assert recovered.labels[7] == "Known"
    pipeline.prepare(frame, [], frame_index=4, timestamp_ms=132.0, face_attempt_budget=0)
    assert 7 not in pipeline.states
    reused = pipeline.prepare(
        frame, [_track()], frame_index=5, timestamp_ms=165.0, face_attempt_budget=0,
    )
    assert reused.labels[7].startswith("Unknown-")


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
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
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
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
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
