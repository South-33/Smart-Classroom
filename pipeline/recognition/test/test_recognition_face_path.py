from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.recognition.anti_spoof import AntiSpoofResult
from pipeline.recognition.adaface_embedder import _FaceDetection
from pipeline.recognition.pose_face_crop import (
    PoseFaceCalibration,
    PoseKeypointFaceEmbedder,
)
from pipeline.runtime.config import AntiSpoofPolicy, AppConfig
from pipeline.recognition.live import (
    LOCKED_IDENTITY_RECHECK_SECONDS,
    RecognitionPipeline,
)
from pipeline.recognition.identity import EnrollmentStore
from pipeline.runtime.types import FaceObservation, MatchResult, PersonTrack


def _pose_points(*, face: bool = True, offset_x: float = 0) -> tuple[tuple[float, float, float], ...]:
    points = np.zeros((17, 3), dtype=np.float32)
    points[5] = (235.0, 420.0, 0.95)
    points[6] = (405.0, 420.0, 0.95)
    points[11] = (270.0, 620.0, 0.95)
    points[12] = (370.0, 620.0, 0.95)
    if face:
        points[0] = (320.0, 220.0, 0.95)
        points[1] = (285.0, 205.0, 0.95)
        points[2] = (355.0, 205.0, 0.95)
    points[:, 0] += offset_x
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
    face_config = AppConfig().face
    backend_id = "test-adaface"

    def __init__(self, detection: _FaceDetection) -> None:
        self.detection = detection
        self.detect_calls = 0

    def detect_best_for_track(self, _frame, _track):
        self.detect_calls += 1
        return self.detection, (0, 0), None


def _track(*, face: bool = True, head_x: float = 320) -> PersonTrack:
    return PersonTrack(
        track_id=7,
        bbox=(190, 150, 450, 650),
        confidence=0.9,
        class_id=0,
        class_name="person",
        pose_keypoints=_pose_points(face=face, offset_x=head_x - 320),
    )


def _lock_state(
    pipeline: RecognitionPipeline,
    track_id: int,
    label: str,
    *,
    score: float = 0.9,
    timestamp_ms: float = 33.0,
):
    state = pipeline.states[track_id]
    state.locked_label = label
    state.locked_score = score
    state.decision_status = "accepted"
    state.decision_label = label
    state.decision_score = score
    state.scores_by_label[label] = [score]
    state.last_match_timestamp_ms = timestamp_ms
    pipeline._pending_faces.pop(track_id, None)
    pipeline._approved_faces.pop(track_id, None)
    pipeline._localize_hard_identity(label=label, track_id=track_id, score=score)
    return state


def test_unmatched_faces_keep_trying_on_new_frames() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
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


def test_locked_identity_does_not_materialize_raw_yuyv_before_recheck(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    track = _track()
    pipeline._state_for(track)
    _lock_state(pipeline, track.track_id, "Alice", timestamp_ms=1_000.0)
    raw = np.zeros((720, 1280, 2), dtype=np.uint8)

    def unexpected_conversion(_frame):
        raise AssertionError("raw pixels should stay unmaterialized before identity recheck")

    monkeypatch.setattr(
        "pipeline.recognition.live.yuyv_to_bgr",
        unexpected_conversion,
    )
    prepared = pipeline.prepare(
        raw,
        [track],
        frame_index=2,
        timestamp_ms=1_000.0 + LOCKED_IDENTITY_RECHECK_SECONDS * 500.0,
    )

    assert prepared.labels[track.track_id] == "Alice"
    assert source.detect_calls == 0


def test_due_identity_recheck_materializes_raw_yuyv_once(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    track = _track()
    pipeline._state_for(track)
    _lock_state(pipeline, track.track_id, "Alice", timestamp_ms=1_000.0)
    raw = np.zeros((720, 1280, 2), dtype=np.uint8)
    conversions = []

    def materialize(frame):
        conversions.append(frame)
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    monkeypatch.setattr(
        "pipeline.recognition.live.yuyv_to_bgr",
        materialize,
    )
    pipeline.prepare(
        raw,
        [track],
        frame_index=2,
        timestamp_ms=1_000.0 + LOCKED_IDENTITY_RECHECK_SECONDS * 1_000.0,
    )

    assert conversions == [raw]
    assert source.detect_calls == 1


def test_strong_match_progress_keeps_fast_identity_cadence() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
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
    config = AppConfig()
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
    assert pipeline.pending_face_count() == 1
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.track.track_id == 8
    assert source.detect_calls == 0


def test_shared_pose_face_is_not_borrowed_by_another_track_even_when_owner_is_locked() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source))
    heads = (
        ((231.25, 230.5, .958), (255.25, 179.875, .887), (152.5, 180.25, .997)),
        ((247, 230.875, .993), (250, 177.625, .896), (154, 167.5, .999)),
    )
    tracks = []
    for index, head in enumerate(heads):
        points = list(_pose_points())
        points[:3] = head
        tracks.append(replace(_track(), track_id=7 + index, pose_keypoints=tuple(points)))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, tracks, frame_index=1, timestamp_ms=33)
    assert pipeline.pending_face_count() == 0
    assert all(pipeline.states[track.track_id].last_face_rejection ==
               "Pose face shared by multiple tracks" for track in tracks)
    _lock_state(pipeline, 7, "Known", timestamp_ms=33)
    pipeline.prepare(frame, tracks, frame_index=2, timestamp_ms=66)
    assert pipeline.pending_face_count() == 0
    assert pipeline.states[7].locked_label == "Known"

    tracks[1] = replace(tracks[1], pose_keypoints=_pose_points(offset_x=300))
    pipeline.prepare(frame, tracks, frame_index=3, timestamp_ms=99)
    assert pipeline.pending_face_count() == 1
    assert pipeline.pop_pending_candidate().track.track_id == 8
    assert source.detect_calls == 0


def test_pose_face_harvest_does_not_budget_unknown_tracks() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source)
    )
    tracks = [
        replace(_track(head_x=100), track_id=7, bbox=(0, 100, 200, 650)),
        replace(_track(head_x=350), track_id=8, bbox=(250, 100, 450, 650)),
        replace(_track(head_x=600), track_id=9, bbox=(500, 100, 700, 650)),
    ]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, tracks, frame_index=1, timestamp_ms=33.0)

    assert pipeline.pending_face_count() == 3
    assert {pipeline.pop_pending_candidate().track.track_id for _ in range(3)} == {7, 8, 9}
    assert source.detect_calls == 0


def test_pose_face_harvest_batches_geometry_without_changing_queue_order(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source)
    pipeline = RecognitionPipeline(AppConfig(), EnrollmentStore(), embedder)
    tracks = [replace(_track(head_x=100 + 40 * (track_id - 7)), track_id=track_id) for track_id in (7, 8, 9)]
    calls: list[list[int]] = []
    original = embedder.geometry_for_tracks

    def counted_batch(batch, frame_shape):
        calls.append([track.track_id for track in batch])
        return original(batch, frame_shape)

    monkeypatch.setattr(embedder, "geometry_for_tracks", counted_batch)
    pipeline.prepare(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        tracks,
        frame_index=1,
        timestamp_ms=33.0,
    )

    assert calls == [[7, 8, 9]]
    assert [pipeline.pop_pending_candidate().track.track_id for _ in tracks] == [7, 8, 9]


def test_unchanged_full_face_queue_does_not_recopy_pixels(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source)
    pipeline = RecognitionPipeline(
        AppConfig(),
        EnrollmentStore(),
        embedder,
        anti_spoof_policy=AntiSpoofPolicy(enabled=False),
    )
    tracks = [replace(_track(head_x=100 + 40 * (track_id - 7)), track_id=track_id) for track_id in range(7, 16)]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    original = embedder.copy_opportunity
    copies = 0

    def counted_copy(frame, geometry):
        nonlocal copies
        copies += 1
        return original(frame, geometry)

    monkeypatch.setattr(embedder, "copy_opportunity", counted_copy)
    pipeline.prepare(frame, tracks, frame_index=1, timestamp_ms=33.0)
    assert copies == 8
    assert pipeline.pending_face_count() == 8

    copies = 0
    pipeline.prepare(frame, tracks, frame_index=2, timestamp_ms=66.0)
    assert copies == 0
    assert pipeline.pending_face_count() == 8


def test_deferred_faces_share_owned_same_frame_scene_after_camera_buffers_change():
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source),
                                   anti_spoof_policy=AntiSpoofPolicy(enabled=False),
                                   collection_interval=lambda *_: 0.)
    tracks = [_track(), replace(_track(), track_id=8, pose_keypoints=_pose_points(offset_x=300))]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    overview = np.full((180, 320, 3), 37, dtype=np.uint8)
    pipeline.prepare(frame, tracks, frame_index=1, timestamp_ms=33., context_frame=overview)
    overview[:] = 255
    frame[:] = 255
    candidates = [pipeline.pop_pending_candidate(), pipeline.pop_pending_candidate()]
    assert all(candidate is not None and candidate.frame_index == 1 for candidate in candidates)
    assert candidates[0].scene is candidates[1].scene
    assert candidates[0].scene.source_shape == (720, 1280)
    assert np.all(candidates[0].scene.image == 37)
    pipeline.close()


def test_face_queue_keeps_best_crop_for_owner_without_evicting_another_track() -> None:
    target: dict[int, object] = {}
    first = SimpleNamespace(capture_rank=(False, 0.4), pad_status="untested")
    better = SimpleNamespace(capture_rank=(False, 0.8), pad_status="untested")
    assert RecognitionPipeline._store_best_face(target, 7, first) == ("added", None)
    assert RecognitionPipeline._store_best_face(target, 7, better) == ("existing", None)
    assert target[7] is better

    for track_id in range(8, 15):
        RecognitionPipeline._store_best_face(
            target, track_id, SimpleNamespace(score=0.5)
        )
    strongest = SimpleNamespace(score=0.9)
    status, evicted = RecognitionPipeline._store_best_face(target, 15, strongest)

    assert status == "rejected"
    assert evicted is None
    assert 15 not in target
    assert set(target) == set(range(7, 15))


def test_full_face_queue_does_not_copy_pixels_for_rejected_tracks(monkeypatch) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source)
    )
    tracks = [replace(_track(head_x=100 + 40 * (track_id - 7)), track_id=track_id) for track_id in range(7, 27)]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    original = pipeline.face_embedder.copy_opportunity
    copied: list[int] = []

    def copy_opportunity(frame, geometry):
        copied.append(1)
        return original(frame, geometry)

    monkeypatch.setattr(pipeline.face_embedder, "copy_opportunity", copy_opportunity)

    pipeline.prepare(frame, tracks, frame_index=1, timestamp_ms=33.0)
    assert len(copied) == 8
    assert pipeline.pending_face_count() == 8
    assert pipeline.progress_snapshot(now_ms=33.0)["admission_rejections"] == 12

    pipeline.prepare(frame, tracks, frame_index=2, timestamp_ms=66.0)
    assert len(copied) == 8
    assert pipeline.pending_face_count() == 8
    assert pipeline.progress_snapshot(now_ms=66.0)["admission_rejections"] == 24


@pytest.mark.parametrize("frontal_first", [True, False])
@pytest.mark.parametrize("frontal_quality", ["useful", "weak_landmarks", "small"])
def test_same_track_queue_prefers_capture_sized_frontal_evidence(frontal_first, frontal_quality) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source))
    frontal = _track()
    points = np.asarray(frontal.pose_keypoints)
    if frontal_quality == "weak_landmarks":
        points[:3, 2] = .7
    elif frontal_quality == "small":
        points[1, 0], points[2, 0] = 310, 330
    frontal = replace(frontal, pose_keypoints=tuple(map(tuple, points)))
    points = np.asarray(_track().pose_keypoints)
    points[1, 0], points[2, 0], points[0, 0] = 250, 390, 370
    side = replace(_track(), pose_keypoints=tuple(map(tuple, points)))
    ordered = [frontal, side] if frontal_first else [side, frontal]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for index, track in enumerate(ordered, 1):
        pipeline.prepare(frame, [track], frame_index=index, timestamp_ms=index * 100)
    selected = pipeline.pop_pending_candidate()
    assert selected is not None
    expected = frontal if frontal_quality == "useful" else side
    assert selected.frame_index == next(i for i, track in enumerate(ordered, 1) if track is expected)


@pytest.mark.parametrize("viable_first", [True, False])
@pytest.mark.parametrize("needed", [frozenset({"center", "right"}), frozenset({"right"}), frozenset()])
def test_live_queue_keeps_a_usable_fallback_while_collecting(viable_first, needed) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source),
        needed_views=lambda *_: needed,
    )
    # Neither view is preferred. The larger face scores higher on span x
    # confidence but cannot pass the capture landmark floor.
    points = np.asarray(_track().pose_keypoints)
    points[0, 0] = 300
    viable = replace(_track(), pose_keypoints=tuple(map(tuple, points)))
    points[1, 0], points[2, 0] = 250, 390
    points[:3, 2] = .70
    weak = replace(_track(), pose_keypoints=tuple(map(tuple, points)))
    ordered = [viable, weak] if viable_first else [weak, viable]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for i, track in enumerate(ordered, 1):
        pipeline.prepare(frame, [track], frame_index=i, timestamp_ms=i * 33)
    selected = pipeline.pop_pending_candidate()
    assert selected is not None
    assert selected.track is (viable if needed else weak)


@pytest.mark.parametrize(("later_ms", "expected_frame"), [(1099, 2), (1100, 3)])
def test_queued_early_face_yields_to_a_usable_source_at_burst_boundary(later_ms, expected_frame) -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source),
        needed_views=lambda *_: frozenset({"center"}),
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=1000)
    first = pipeline.pop_pending_candidate()
    assert first is not None
    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=1067)
    # The second source was queued while the first was still being processed.
    first.evidence.record_capture({
        "status": "queued", "source_frame_index": 1, "source_timestamp_ms": 1000,
        "track_epoch_frame_index": first.track_epoch_frame_index, "seed_reference_count": 0,
    }, burst_interval_ms=100)
    points = np.asarray(_track().pose_keypoints)
    points[1, 0], points[2, 0] = 290, 350
    smaller = replace(_track(), pose_keypoints=tuple(map(tuple, points)))
    pipeline.prepare(frame, [smaller], frame_index=3, timestamp_ms=later_ms)
    selected = pipeline.pop_pending_candidate()
    assert selected is not None and selected.frame_index == expected_frame


def test_full_face_queue_eventually_admits_every_persistent_unknown_track() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source)
    )
    tracks = [replace(_track(head_x=100 + 40 * (track_id - 7)), track_id=track_id) for track_id in range(7, 27)]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    for frame_index in range(1, 7):
        pipeline.prepare(
            frame,
            tracks,
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.0,
        )
        if frame_index == 1:
            waiting = pipeline.progress_snapshot(now_ms=233.0)
            assert waiting["unknown_tracks"] == len(tracks)
            assert waiting["oldest_unadmitted_age_ms"] > 0
        for _ in range(4):
            if pipeline.pop_pending_candidate() is None:
                break
        progress = pipeline.progress_snapshot(now_ms=frame_index * 33.0)
        if all(track["first_admitted_frame_index"] is not None for track in progress["tracks"]):
            break

    assert len(progress["tracks"]) == len(tracks)
    assert all(track["first_admitted_frame_index"] is not None for track in progress["tracks"])
    assert progress["oldest_unadmitted_age_ms"] is None
    assert progress["queue_evictions"] == 0


def test_progress_queue_age_starts_when_face_enters_queue() -> None:
    pipeline = _anti_spoof_pipeline()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    pending = pipeline._pending_faces[7]
    pending.queue_entered_at_ms = 1_000.0

    progress = pipeline.progress_snapshot(now_ms=1_250.0)

    assert progress["oldest_queue_age_ms"] == 250.0
    assert progress["tracks"][0]["face_work_age_ms"] == 250.0


def _anti_spoof_pipeline() -> RecognitionPipeline:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source)
    config = AppConfig()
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


@pytest.mark.parametrize("first_is_live", [True, False])
def test_live_queued_crop_keeps_its_pad_and_wins_over_ambiguous_crop(tmp_path, first_is_live) -> None:
    from pipeline.recognition.candidate_gallery import CandidateFaceStore

    pipeline = _anti_spoof_pipeline()
    frame = np.repeat(np.random.default_rng(771).integers(45, 211, (720, 1280, 1), dtype=np.uint8), 3, axis=2)
    live = AntiSpoofResult(live_score=.99, spoof_score=.005, predicted_class=1)
    ambiguous = AntiSpoofResult(live_score=.6, spoof_score=.2, predicted_class=1)
    results = [live, ambiguous] if first_is_live else [ambiguous, live]
    for index, result in enumerate(results, 1):
        pipeline.prepare(frame, [_track()], frame_index=index, timestamp_ms=index * 1000)
        pad = pipeline.pop_pending_anti_spoof_candidate()
        assert pad is not None
        if result is ambiguous:
            pad.pending.score *= 2  # Bigger geometry does not override PAD.
        pipeline.resolve_anti_spoof(pad, result)
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None and candidate.frame_index == (1 if first_is_live else 2)
    gallery = CandidateFaceStore(tmp_path / "faces.sqlite3", backend_id=pipeline.face_embedder.backend_id)
    assert gallery.record_candidate(candidate, _observation(), run_id="run", slot_id="A",
                                    camera_role="inside", fallback_timestamp_ms=2000)
    assert candidate.pad_status == "live" and candidate.pad_live_score == .99
    prepared = pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=3000)
    snapshot = pipeline.resolve(prepared, [])[0].payload()
    assert snapshot["frame_index"] == 3
    assert snapshot["face_capture"]["source_frame_index"] == candidate.frame_index
    assert snapshot["face_capture"]["pad_status"] == "live"
    assert snapshot["face_capture"]["status"] == "queued"
    gallery.close()


@pytest.mark.parametrize(("last_live_score", "expected_frame", "result"), [(.99, 3, "queued"), (.6, 2, "rate")])
def test_burst_timing_still_respects_pad_in_approved_queue(tmp_path, last_live_score, expected_frame, result) -> None:
    from pipeline.recognition.candidate_gallery import CandidateFaceStore

    pipeline = _anti_spoof_pipeline()
    gallery = CandidateFaceStore(
        tmp_path / "faces.sqlite3", backend_id=pipeline.face_embedder.backend_id,
        burst_interval_seconds=.1,
    )
    source = {"run_id": "run", "slot_id": "B"}
    pipeline.needed_views = lambda track, epoch: gallery.needed_capture_views(track, epoch, **source)
    frame = np.repeat(np.random.default_rng(771).integers(45, 211, (720, 1280, 1), dtype=np.uint8), 3, axis=2)
    for i, (ts, live_score) in enumerate([(1000, .99), (1067, .99), (1100, last_live_score)], 1):
        pipeline.prepare(frame, [_track()], frame_index=i, timestamp_ms=ts)
        pad = pipeline.pop_pending_anti_spoof_candidate()
        assert pad is not None
        pipeline.resolve_anti_spoof(pad, AntiSpoofResult(live_score=live_score, spoof_score=.01, predicted_class=1))
        if i == 1:
            first = pipeline.pop_pending_candidate()
            assert gallery.record_candidate(first, _observation(), **source, camera_role="outside", fallback_timestamp_ms=ts)
    selected = pipeline.pop_pending_candidate()
    assert selected.frame_index == expected_frame
    assert gallery.record_candidate(
        selected, replace(_observation(), embedding_norm=26.), **source, camera_role="outside", fallback_timestamp_ms=1200,
    ).status == result
    if result == "rate":
        assert selected.evidence.face_capture["embedding_norm"] == 26.
        assert selected.evidence.second_capture_due == (1, 1100)
    else:
        assert selected.evidence.second_capture_due is None
    gallery.close()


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


def test_identity_lock_clears_prelock_pad_crop() -> None:
    pipeline = _anti_spoof_pipeline()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)

    _lock_state(pipeline, 7, "Alice")

    assert pipeline.pop_pending_anti_spoof_candidate() is None
    assert pipeline.approved_face_count() == 0


def test_strong_competing_match_restarts_pending_identity_confirmation() -> None:
    config = AppConfig()
    config.face.min_track_face_hits = 3
    pipeline = RecognitionPipeline(config, EnrollmentStore(), _SourceEmbedder(_detection(bbox=(20, 20, 120, 120))))
    pipeline.prepare(np.zeros((720, 1280, 3), dtype=np.uint8), [_track()], frame_index=1, timestamp_ms=33)
    state = pipeline.states[7]

    def strong(label: str) -> None:
        pipeline._apply_match(7, state, MatchResult(
            best_label=label, best_score=.9, second_label=None, second_score=None,
            score_margin=None, accepted_label=label, is_known=True, status="accepted",
        ))

    for label in ("Alice", "Alice", "Bob", "Alice"):
        strong(label)
    assert state.locked_label is None
    strong("Alice")
    assert state.locked_label is None
    strong("Alice")
    assert state.locked_label == "Alice"


def test_locked_identity_rechecks_after_source_time_interval() -> None:
    pipeline = _anti_spoof_pipeline()
    pipeline.config.face.min_track_face_hits = 1
    pipeline._matcher = SimpleNamespace(match=lambda *_args: MatchResult(
        best_label="Alice", best_score=.91, second_label=None,
        second_score=None, score_margin=None, accepted_label="Alice",
        is_known=True, status="accepted",
    ))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    first = pipeline.pop_pending_anti_spoof_candidate()
    assert first is not None
    assert pipeline.resolve_anti_spoof(
        first, AntiSpoofResult(live_score=.99, spoof_score=.005, predicted_class=1)
    ) == "live"
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    pipeline.resolve_candidate(candidate, _observation())
    state = pipeline.states[7]
    assert state.locked_label == "Alice"
    assert pipeline.pending_face_count() == 0

    due_ms = 33.0 + LOCKED_IDENTITY_RECHECK_SECONDS * 1000.0
    before = pipeline.prepare(
        frame, [_track()], frame_index=2, timestamp_ms=due_ms - 1.0
    )
    assert before.labels[7] == "Alice"
    assert pipeline.pending_face_count() == 0

    pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=due_ms)
    recheck = pipeline.pop_pending_anti_spoof_candidate()
    assert recheck is not None
    assert pipeline.resolve_anti_spoof(
        recheck, AntiSpoofResult(live_score=.99, spoof_score=.005, predicted_class=1)
    ) == "live"
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    pipeline.resolve_candidate(candidate, _observation())
    assert state.locked_label == "Alice"
    assert state.decision_reason == "Locked identity reverified"
    assert state.last_match_timestamp_ms == due_ms


def test_strong_contradictory_recheck_revokes_locked_identity() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    _lock_state(pipeline, 7, "Alice", timestamp_ms=33.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 1
    pipeline._matcher = SimpleNamespace(match=lambda *_args: MatchResult(
        best_label="Bob", best_score=.92, second_label="Alice",
        second_score=.20, score_margin=.72, accepted_label="Bob",
        is_known=True, status="accepted",
    ))

    due_ms = 33.0 + LOCKED_IDENTITY_RECHECK_SECONDS * 1000.0
    prepared = pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=due_ms)
    assert len(prepared.candidates) == 1
    pipeline.resolve(prepared, [_observation()])

    state = pipeline.states[7]
    assert state.locked_label is None
    assert state.decision_status == "unknown"
    assert "contradicted by Bob" in state.decision_reason
    assert state.gallery_epoch_frame_index == 2
    assert prepared.candidates[0].track_epoch_frame_index == 2
    assert pipeline.hard_identities["Alice"].current_track_id is None


def test_known_visitor_finishes_initial_collection_then_returns_to_sparse_rechecks() -> None:
    pipeline = _anti_spoof_pipeline()
    completed_epochs = set()
    pipeline.collection_interval = lambda _track, epoch: None if epoch in completed_epochs else .35
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=1000)
    state = _lock_state(pipeline, 7, "Alice", timestamp_ms=1000)
    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=1349)
    assert pipeline.pop_pending_anti_spoof_candidate() is None
    pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=1350)
    candidate = pipeline.pop_pending_anti_spoof_candidate()
    assert candidate is not None
    assert candidate.pending.frame_index == 3
    state.last_match_timestamp_ms = 1350
    pipeline.prepare(frame, [_track()], frame_index=4, timestamp_ms=1700)
    assert pipeline.pop_pending_anti_spoof_candidate() is not None
    completed_epochs.add(state.gallery_epoch_frame_index)
    state.last_match_timestamp_ms = 1700
    pipeline.prepare(frame, [_track()], frame_index=5, timestamp_ms=2050)
    assert pipeline.pop_pending_anti_spoof_candidate() is None
    pipeline.prepare(frame, [_track()], frame_index=6, timestamp_ms=7700)
    assert pipeline.pop_pending_anti_spoof_candidate() is not None
    state.last_match_timestamp_ms = 7700
    pipeline.prepare(frame, [replace(_track(), association_stage="high", association_reciprocal=False)], frame_index=7, timestamp_ms=8050)
    assert state.gallery_epoch_frame_index not in completed_epochs
    assert pipeline.pop_pending_anti_spoof_candidate() is not None


def test_locked_early_collection_skips_ambiguous_pad_for_adaface_and_throttles_pad() -> None:
    pipeline = _anti_spoof_pipeline()
    pipeline.collection_interval = lambda _track, _epoch: 0.35
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=1000.0)
    _lock_state(pipeline, 7, "Alice", timestamp_ms=1000.0)

    # Early collection poll with ambiguous PAD must NOT enqueue AdaFace.
    pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=1350.0)
    pad_candidate = pipeline.pop_pending_anti_spoof_candidate()
    assert pad_candidate is not None
    assert pipeline.resolve_anti_spoof(
        pad_candidate,
        AntiSpoofResult(live_score=0.60, spoof_score=0.20, predicted_class=1),
    ) == "ambiguous"
    assert pipeline.pop_pending_candidate() is None

    # Must respect collection_interval before re-polling PAD (no 30 FPS spin).
    pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=1699.0)
    assert pipeline.pop_pending_anti_spoof_candidate() is None

    # At next collection interval, a live PAD crop DOES enqueue AdaFace.
    pipeline.prepare(frame, [_track()], frame_index=4, timestamp_ms=1700.0)
    pad_candidate = pipeline.pop_pending_anti_spoof_candidate()
    assert pad_candidate is not None
    assert pipeline.resolve_anti_spoof(
        pad_candidate,
        AntiSpoofResult(live_score=0.99, spoof_score=0.005, predicted_class=1),
    ) == "live"
    approved = pipeline.pop_pending_candidate()
    assert approved is not None
    assert approved.frame_index == 4

    # Once the 6s locked identity recheck is due, even ambiguous PAD runs AdaFace.
    due_ms = 1000.0 + LOCKED_IDENTITY_RECHECK_SECONDS * 1000.0
    pipeline.prepare(frame, [_track()], frame_index=5, timestamp_ms=due_ms)
    pad_candidate = pipeline.pop_pending_anti_spoof_candidate()
    assert pad_candidate is not None
    assert pipeline.resolve_anti_spoof(
        pad_candidate,
        AntiSpoofResult(live_score=0.60, spoof_score=0.20, predicted_class=1),
    ) == "ambiguous"
    approved = pipeline.pop_pending_candidate()
    assert approved is not None
    assert approved.frame_index == 5


def test_locked_early_collection_skips_small_and_edge_faces_before_pad() -> None:
    pipeline = _anti_spoof_pipeline()
    pipeline.collection_interval = lambda _track, _epoch: 0.35
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=1000.0)
    _lock_state(pipeline, 7, "Alice", timestamp_ms=1000.0)

    # Small face (< MIN_CAPTURE_EYE_SPAN_PX / MIN_CAPTURE_FACE_SIDE_PX) must be skipped before PAD on early poll.
    small_points = np.zeros((17, 3), dtype=np.float32)
    small_points[0] = (320.0, 220.0, 0.95)
    small_points[1] = (310.0, 215.0, 0.95)
    small_points[2] = (330.0, 215.0, 0.95)
    small_points[5] = (280.0, 300.0, 0.95)
    small_points[6] = (360.0, 300.0, 0.95)
    small_track = PersonTrack(
        track_id=7,
        bbox=(260, 180, 380, 420),
        confidence=0.95,
        pose_keypoints=tuple(tuple(float(v) for v in pt) for pt in small_points),
    )
    pipeline.prepare(frame, [small_track], frame_index=2, timestamp_ms=1350.0)
    assert pipeline.pop_pending_anti_spoof_candidate() is None

    # Face touching the left frame edge (< 2px margin) must also be skipped before PAD on early poll.
    edge_track = PersonTrack(
        track_id=7,
        bbox=(0, 140, 260, 680),
        confidence=0.95,
        pose_keypoints=_pose_points(offset_x=-260.0),
    )
    pipeline.prepare(frame, [edge_track], frame_index=3, timestamp_ms=1700.0)
    assert pipeline.pop_pending_anti_spoof_candidate() is None

    # Once the 6s locked identity recheck is due, even a small face still enters PAD for reverification.
    due_ms = 1000.0 + LOCKED_IDENTITY_RECHECK_SECONDS * 1000.0
    pipeline.prepare(frame, [small_track], frame_index=4, timestamp_ms=due_ms)
    assert pipeline.pop_pending_anti_spoof_candidate() is not None


def test_face_queue_status_does_not_keep_a_stale_crop_rejection() -> None:
    pipeline = _anti_spoof_pipeline()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bad = pipeline.prepare(frame, [_track(face=False)], frame_index=1, timestamp_ms=33.0)
    assert pipeline.resolve(bad, [])[0].face_rejection_reason is not None
    good = pipeline.prepare(frame, [_track()], frame_index=2, timestamp_ms=66.0)
    snapshot = pipeline.resolve(good, [])[0]
    assert snapshot.face_rejection_reason is None
    assert snapshot.face_work_status == "waiting_pad"
    progress = pipeline.progress_snapshot(now_ms=66.0)
    assert progress["tracks"] == [{
        "track_id": 7,
        "is_known": False,
        "face_work_status": "waiting_pad",
        "first_seen_frame_index": 1,
        "first_eligible_frame_index": 2,
        "first_admitted_frame_index": 2,
        "face_work_frame_index": 2,
        "face_work_age_ms": 0.0,
        "pad_frame_index": None,
        "match_frame_index": None,
        "admission_rejections": 0,
        "queue_evictions": 0,
    }]
    candidate = pipeline.pop_pending_anti_spoof_candidate()
    assert candidate is not None
    pipeline.resolve_anti_spoof(candidate, AntiSpoofResult(live_score=.99, spoof_score=.005, predicted_class=1))
    assert pipeline.resolve(good, [])[0].face_work_status == "waiting_id"


def test_saved_pose_face_survives_track_disappearance_until_adaface_runs() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    embedder = PoseKeypointFaceEmbedder(source)
    config = AppConfig()
    pipeline = RecognitionPipeline(config, EnrollmentStore(), embedder)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    pipeline.prepare(frame, [], frame_index=2, timestamp_ms=66.0)

    assert pipeline.pending_face_count() == 1
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.track.track_id == 7


def test_saved_face_keeps_source_gallery_epoch_across_track_recovery() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source)
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 1
    pipeline.prepare(
        frame, [], frame_index=2, timestamp_ms=66.0, lost_track_ids=(7,)
    )
    pipeline.prepare(frame, [_track()], frame_index=3, timestamp_ms=99.0)

    assert pipeline.states[7].gallery_epoch_frame_index == 3
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    assert candidate.frame_index == 1
    assert candidate.track_epoch_frame_index == 1


def test_late_saved_face_records_evidence_without_owning_an_expired_track() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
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
    assert pipeline.hard_identities.get("Known") is None
    retired = pipeline.progress_snapshot(now_ms=66.0)["recent_retirements"][-1]
    assert retired["track_id"] == 7
    assert retired["match_frame_index"] == 1
    assert retired["confirmed"] is True

    pipeline.prepare(
        frame, [replace(_track(), track_id=8)], frame_index=3, timestamp_ms=99.0,
    )
    candidate = pipeline.pop_pending_candidate()
    assert candidate is not None
    pipeline.resolve_candidate(candidate, _observation())
    assert pipeline.hard_identities["Known"].current_track_id == 8


def test_side_by_side_overlap_keeps_hard_identities_when_association_is_clear() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    first = replace(_track(), track_id=144, bbox=(100, 100, 400, 700))
    second = replace(_track(), track_id=152, bbox=(500, 100, 800, 700))

    pipeline.prepare(
        frame,
        [first, second],
        frame_index=1,
        timestamp_ms=33.0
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
        timestamp_ms=66.0
    )

    assert overlapping.labels[144] == "Alice"
    assert overlapping.labels[152] == "Bob"
    assert pipeline.states[144].locked_label == "Alice"
    assert pipeline.states[152].locked_label == "Bob"


def test_low_association_margin_does_not_revoke_owned_names() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    foreground = replace(_track(), track_id=21, bbox=(300, 80, 1050, 1060))
    background = replace(_track(), track_id=22, bbox=(1200, 430, 1380, 820))

    pipeline.prepare(
        frame,
        [foreground, background],
        frame_index=1,
        timestamp_ms=33.0
    )
    for track_id, label in ((21, "Foreground"), (22, "Background")):
        state = _lock_state(pipeline, track_id, label, timestamp_ms=33.0)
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
        timestamp_ms=66.0
    )

    assert {track.track_id for track in prepared.tracks} == {21, 22}
    assert prepared.labels[21] == "Foreground"
    assert pipeline.states[21].locked_label == "Foreground"
    assert prepared.labels[22] == "Background"
    assert pipeline.states[22].locked_label == "Background"

    background = replace(background, association_margin=-0.02, association_reciprocal=False)
    after = pipeline.prepare(frame, [foreground, background], frame_index=3,
                             timestamp_ms=99.0)
    snapshot = {v.track_id: v for v in pipeline.resolve(after, [])}[22]
    assert snapshot.is_known and snapshot.label == "Background"
    assert snapshot.association_ambiguous  # Exposed without revoking identity.






def test_hard_identity_survives_occlusion_unlocalized_and_face_relocalizes_it() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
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
        _track(head_x=550),
        track_id=8,
        bbox=(430, 120, 680, 690),
        association_stage="high",
        association_cost=0.03,
        association_margin=0.45,
        association_reciprocal=True,
    )
    pipeline.prepare(
        frame, [moving, stationary], frame_index=1, timestamp_ms=33.0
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
        timestamp_ms=66.0
    )

    assert all(label != "Alice" for label in overlapped.labels.values())
    assert 7 not in pipeline.states
    assert pipeline.states[8].locked_label is None
    lineage = pipeline.hard_identities.get("Alice")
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
    assert pipeline.hard_identities["Alice"].current_track_id == 7
    assert pipeline.states[8].locked_label is None




def test_same_tracker_recovers_identity_until_tracker_expires_it() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(AppConfig(), EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pipeline.prepare(frame, [_track()], frame_index=1, timestamp_ms=33.0)
    state = pipeline.states[7]
    state.locked_label = "Known"
    state.locked_score = 0.9
    state.face_capture = {
        "last_queued_source_frame_index": 1,
        "last_queued_source_timestamp_ms": 33.0,
        "last_queued_track_epoch_frame_index": 1,
    }
    assert state.gallery_epoch_frame_index == 1
    pipeline.prepare(
        frame, [], frame_index=2, timestamp_ms=66.0, lost_track_ids=(7,),
    )
    assert pipeline.states[7] is state
    assert state.gallery_epoch_frame_index == 1
    recovered = pipeline.prepare(
        frame, [_track()], frame_index=3, timestamp_ms=99.0,
    )
    assert recovered.labels[7] == "Known"
    assert state.gallery_epoch_frame_index == 3
    pipeline.prepare(frame, [], frame_index=4, timestamp_ms=132.0)
    assert 7 not in pipeline.states
    retired = pipeline.progress_snapshot(now_ms=132.0)["recent_retirements"][-1]
    assert retired["track_id"] == 7
    assert retired["confirmed"] is True
    assert retired["first_seen_frame_index"] == 1
    assert retired["last_queued_source_frame_index"] == 1
    assert retired["last_queued_source_timestamp_ms"] == 33.0
    assert retired["last_queued_track_epoch_frame_index"] == 1
    reused = pipeline.prepare(
        frame, [_track()], frame_index=5, timestamp_ms=165.0,
    )
    assert reused.labels[7].startswith("Unknown-")


def test_association_ambiguity_starts_one_new_gallery_epoch() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(AppConfig(), EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    clear = replace(
        _track(),
        association_stage="high",
        association_margin=0.4,
        association_reciprocal=True,
    )
    ambiguous = replace(
        clear,
        association_margin=-0.01,
        association_reciprocal=False,
    )

    pipeline.prepare(frame, [clear], frame_index=1, timestamp_ms=33.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 1
    pipeline.prepare(frame, [clear], frame_index=2, timestamp_ms=66.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 1
    pipeline.prepare(frame, [ambiguous], frame_index=3, timestamp_ms=99.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 3
    pipeline.prepare(frame, [ambiguous], frame_index=4, timestamp_ms=132.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 3
    pipeline.prepare(frame, [clear], frame_index=5, timestamp_ms=165.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 3
    pipeline.prepare(frame, [ambiguous], frame_index=6, timestamp_ms=198.0)
    assert pipeline.states[7].gallery_epoch_frame_index == 6


def test_new_tracker_id_does_not_inherit_retired_identity_by_position() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
    config.model.yolo_task = "detect"
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    pipeline.prepare(
        frame,
        [_track()],
        frame_index=1,
        timestamp_ms=33.0
    )
    pipeline.states[7].locked_label = "Known"
    pipeline.states[7].locked_score = 0.9
    pipeline.prepare(frame, [], frame_index=2, timestamp_ms=66.0)
    replacement = replace(_track(), track_id=8)
    prepared = pipeline.prepare(
        frame,
        [replacement],
        frame_index=3,
        timestamp_ms=99.0
    )

    assert pipeline.states[8].locked_label is None
    assert prepared.labels[8].startswith("Unknown-")


def test_one_enrolled_identity_cannot_hard_lock_two_clear_tracks() -> None:
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    config = AppConfig()
    config.model.yolo_task = "detect"
    config.face.min_track_face_hits = 1
    pipeline = RecognitionPipeline(config, EnrollmentStore(), source)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    first = replace(_track(), track_id=7, bbox=(100, 100, 300, 650))
    second = replace(_track(head_x=600), track_id=8, bbox=(500, 100, 700, 650))

    pipeline.prepare(frame, [first, second], frame_index=1, timestamp_ms=33.0)
    _lock_state(pipeline, 7, "Known", timestamp_ms=33.0)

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


def test_pose_pad_device_geometry_is_reused_across_faces() -> None:
    """Crowded frames compare every face, but normalize each display only once."""
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source),
        anti_spoof_policy=AntiSpoofPolicy(enabled=True, runtime="cpu", model_path="unused-in-policy-test.onnx"),
    )
    tracks = [
        replace(_track(head_x=index * 180 + 85), track_id=index, bbox=(index * 180, 100, index * 180 + 170, 650))
        for index in range(1, 4)
    ]

    class Device:
        def __init__(self):
            self.calls = 0
            self.class_name = "cell phone"

        @property
        def bbox(self):
            self.calls += 1
            return (200, 100, 420, 420)

    device = Device()
    pipeline.prepare(
        np.zeros((720, 1280, 3), dtype=np.uint8), tracks,
        frame_index=1, timestamp_ms=33.0, auxiliary_detections=[device],
    )
    assert pipeline.pending_face_count() == 3
    assert device.calls == 1


def test_unlocked_tracks_take_priority_over_locked_rechecks() -> None:
    """Unknown tracks crossing the door are popped before routine locked rechecks."""
    source = _SourceEmbedder(_detection(bbox=(20, 20, 120, 120)))
    pipeline = RecognitionPipeline(
        AppConfig(), EnrollmentStore(), PoseKeypointFaceEmbedder(source),
        anti_spoof_policy=AntiSpoofPolicy(enabled=True, runtime="cpu", model_path="unused-in-policy-test.onnx"),
    )
    locked_track = replace(_track(head_x=200), track_id=1, bbox=(120, 100, 280, 650))
    unknown_track = replace(_track(head_x=500), track_id=2, bbox=(420, 100, 580, 650))
    locked_state = pipeline._state_for(locked_track)
    locked_state.locked_label = "Alice"
    locked_state.last_match_timestamp_ms = 0.0

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Queue locked recheck first, then unknown track.
    pipeline.prepare(frame, [locked_track], frame_index=1, timestamp_ms=10_000.0)
    pipeline.prepare(frame, [locked_track, unknown_track], frame_index=2, timestamp_ms=10_033.0)

    first_pad = pipeline.pop_pending_anti_spoof_candidate()
    second_pad = pipeline.pop_pending_anti_spoof_candidate()
    assert first_pad is not None and first_pad.track.track_id == 2
    assert second_pad is not None and second_pad.track.track_id == 1

    # Resolve locked PAD first, then unknown PAD; unknown should still pop first for AdaFace.
    live_result = AntiSpoofResult(live_score=0.99, spoof_score=0.01, predicted_class=1)
    pipeline.resolve_anti_spoof(second_pad, live_result)
    pipeline.resolve_anti_spoof(first_pad, live_result)
    first_id = pipeline.pop_pending_candidate()
    second_id = pipeline.pop_pending_candidate()
    assert first_id is not None and first_id.track.track_id == 2
    assert second_id is not None and second_id.track.track_id == 1

    # A locked recheck that has waited >= 1s is promoted back into round-robin so it never starves.
    pipeline.prepare(frame, [locked_track, unknown_track], frame_index=3, timestamp_ms=10_066.0)
    pipeline._pending_faces[1].queue_entered_at_ms -= 1_500.0
    pipeline._last_pad_track_id = 2
    promoted_pad = pipeline.pop_pending_anti_spoof_candidate()
    assert promoted_pad is not None and promoted_pad.track.track_id == 1
