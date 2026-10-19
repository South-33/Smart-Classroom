from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np

from pipeline.recognition.pose_face_crop import (
    PoseFaceCalibration,
    PoseEnrollmentDetector,
    ADAFACE_LANDMARKS,
    _solve_three_point_landmarks,
    _ordered_pose_eye_nose,
    copy_pose_face_opportunity,
    pose_face_geometries,
    pose_face_geometry,
    pose_face_detection,
    materialize_pose_face,
)
from pipeline.runtime.config import FaceConfig
from pipeline.runtime.types import PersonTrack
from pipeline.pose.yolo_pose_frame import PoseFrameDetections


def test_native_pose_geometry_library_is_loaded_once(monkeypatch) -> None:
    from pipeline.recognition import native_pose_geometry

    library = object()
    calls = []
    monkeypatch.setattr(native_pose_geometry.sys, "platform", "linux")
    monkeypatch.setattr(native_pose_geometry, "_LOADED_LIBRARY", None)
    monkeypatch.setattr(native_pose_geometry, "_LOAD_ERROR", None)
    monkeypatch.setattr(
        native_pose_geometry,
        "_load_library",
        lambda: calls.append(1) or library,
    )

    assert native_pose_geometry._try_library() is library
    assert native_pose_geometry._try_library() is library
    assert calls == [1]


def test_pose_face_geometry_batch_keeps_tiny_batches_on_scalar(monkeypatch) -> None:
    import pipeline.recognition.pose_face_crop as face

    tracks = [
        PersonTrack(track_id, (0, 0, 10, 10), .9)
        for track_id in (1, 2, 3)
    ]
    scalar_calls: list[int] = []

    def scalar(track, _frame_shape, _face_config, _calibration):
        scalar_calls.append(track.track_id)
        return None, f"scalar-{track.track_id}"

    monkeypatch.setattr(face, "pose_face_geometry", scalar)
    monkeypatch.setattr(
        face,
        "_native_pose_face_geometries",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("tiny batches must not enter native geometry")
        ),
    )

    results = face.pose_face_geometries(tracks, (720, 1280, 3), FaceConfig())

    assert scalar_calls == [1, 2, 3]
    assert results == [
        (None, "scalar-1"),
        (None, "scalar-2"),
        (None, "scalar-3"),
    ]


def test_enrollment_restores_source_geometry_and_rejects_multiple_students() -> None:
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    calibration = PoseFaceCalibration(max_nose_offset_ratio=.01)
    detector = PoseEnrollmentDetector(SimpleNamespace(input_size=(640, 384)), FaceConfig(), calibration, person_confidence=.18)
    prepared = detector.prepare_detection_batch([frame])
    points = np.asarray(_pose_points(), dtype=np.float32)[None, ...]
    points[..., :2] *= .5
    points[..., 1] += 12
    output = PoseFrameDetections(
        boxes=np.asarray([[95, 87, 225, 337], [0, 0, 10, 10]], dtype=np.float32),
        confidences=np.asarray([.9, .02], dtype=np.float32),
        keypoints=np.concatenate([points, points]),
    )
    detection, rejection = detector.finish_prepared_detection_batch([frame], prepared, [output])[0]
    expected, _ = pose_face_detection(frame, PersonTrack(0, (190, 150, 450, 650), .9, pose_keypoints=_pose_points()), FaceConfig())
    assert rejection is None
    assert detection is not None and expected is not None
    assert detection.pose is None  # Inferred mouth points cannot verify head angles.
    assert detection.bbox == expected.bbox
    np.testing.assert_array_equal(detection.aligned, expected.aligned)
    np.testing.assert_array_equal(detection.landmarks, expected.landmarks)
    output.confidences[1] = .8
    assert detector.finish_prepared_detection_batch([frame], prepared, [output])[0][0] is None


def test_live_pose_embedder_does_not_compute_unused_head_pose(monkeypatch) -> None:
    import pipeline.recognition.pose_face_crop as face

    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    track = PersonTrack(
        7, (190, 150, 450, 650), .9, pose_keypoints=_pose_points()
    )
    geometry, rejection = pose_face_geometry(track, frame.shape, FaceConfig())
    assert rejection is None and geometry is not None
    opportunity = copy_pose_face_opportunity(frame, geometry)
    assert opportunity is not None

    class Source:
        face_config = FaceConfig()
        backend_id = "test"
        def close(self):
            pass

    embedder = face.PoseKeypointFaceEmbedder(Source())

    def forbidden(*_args, **_kwargs):
        raise AssertionError("live recognition must not compute unused face head pose")

    monkeypatch.setattr(face, "estimate_face_pose", forbidden)
    detection = embedder.materialize_opportunity(opportunity)
    direct, offset, direct_rejection = embedder.detect_best_for_track(frame, track)

    assert detection.pose is None
    assert direct_rejection is None and direct is not None
    assert direct.pose is None
    assert offset == (0, 0)


def test_native_face_metrics_use_observed_eyes_without_changing_alignment() -> None:
    from dataclasses import replace

    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    track = PersonTrack(7, (190, 150, 450, 650), .9, pose_keypoints=_pose_points())
    geometry, rejection = pose_face_geometry(track, frame.shape, FaceConfig())
    assert rejection is None and geometry is not None
    opportunity = copy_pose_face_opportunity(frame, geometry)
    assert opportunity is not None
    inferred = opportunity.landmarks.copy()
    inferred[1, 0] += 40
    detection = materialize_pose_face(replace(opportunity, landmarks=inferred), FaceConfig(), estimate_pose=False)
    assert detection.metrics["inter_eye_distance_px"] == 70
    np.testing.assert_array_equal(detection.source_landmarks, opportunity.source_landmarks)
    np.testing.assert_array_equal(detection.aligned, cv2.warpAffine(opportunity.alignment_crop, opportunity.transform, (112, 112)))


def test_enrollment_does_not_compute_discarded_head_pose(monkeypatch) -> None:
    import pipeline.recognition.pose_face_crop as face

    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    detector = PoseEnrollmentDetector(
        SimpleNamespace(input_size=(640, 384)),
        FaceConfig(),
        PoseFaceCalibration(),
        person_confidence=.18,
    )
    prepared = detector.prepare_detection_batch([frame])
    points = np.asarray(_pose_points(), dtype=np.float32)[None, ...]
    points[..., :2] *= .5
    points[..., 1] += 12
    output = PoseFrameDetections(
        boxes=np.asarray([[95, 87, 225, 337]], dtype=np.float32),
        confidences=np.asarray([.9], dtype=np.float32),
        keypoints=points,
    )

    def forbidden(*_args, **_kwargs):
        raise AssertionError("enrollment must not compute discarded head pose")

    monkeypatch.setattr(face, "estimate_face_pose", forbidden)
    detection, rejection = detector.finish_prepared_detection_batch(
        [frame], prepared, [output]
    )[0]

    assert rejection is None
    assert detection is not None
    assert detection.pose is None
    assert set(detection.metrics) == {"laplacian_var", "mean_luma"}


def _pose_points(confidence: float = 0.95) -> tuple[tuple[float, float, float], ...]:
    points = np.zeros((17, 3), dtype=np.float32)
    points[0] = (320.0, 220.0, confidence)
    points[1] = (285.0, 205.0, confidence)
    points[2] = (355.0, 205.0, confidence)
    points[5] = (235.0, 420.0, confidence)
    points[6] = (405.0, 420.0, confidence)
    return tuple(tuple(float(value) for value in point) for point in points)


def test_split_pose_harvest_preserves_crop_transform_and_score() -> None:
    frame = np.arange(720 * 1280 * 3, dtype=np.uint8).reshape(720, 1280, 3)
    track = PersonTrack(7, (190, 150, 450, 650), .9, pose_keypoints=_pose_points())
    geometry, rejection = pose_face_geometry(track, frame.shape, FaceConfig())

    assert rejection is None and geometry is not None
    opportunity = copy_pose_face_opportunity(frame, geometry)
    assert opportunity is not None
    x1, y1, x2, y2 = geometry.bbox
    expected_score = geometry.confidence * float(
        np.linalg.norm(geometry.source_landmarks[0] - geometry.source_landmarks[1])
    )

    np.testing.assert_array_equal(opportunity.crop, frame[y1:y2, x1:x2])
    expected_aligned = cv2.warpAffine(frame, geometry.transform, (112, 112))
    actual_aligned = materialize_pose_face(opportunity, FaceConfig(), estimate_pose=False).aligned
    # Translating OpenCV's source origin can change interpolation rounding by
    # one level. It must not remove source pixels or create a black canvas.
    np.testing.assert_allclose(actual_aligned, expected_aligned, atol=1)
    direct, rejection = pose_face_detection(frame, track, FaceConfig(), estimate_pose=False)
    assert rejection is None and direct is not None
    np.testing.assert_array_equal(actual_aligned, direct.aligned)
    assert np.shares_memory(opportunity.crop, opportunity.alignment_crop)
    assert opportunity.score == expected_score


def test_raw_yuyv_pose_opportunity_matches_full_bgr_pixels() -> None:
    rng = np.random.default_rng(20261012)
    raw = rng.integers(0, 256, (720, 1280, 2), dtype=np.uint8)
    bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUY2)
    track = PersonTrack(7, (190, 150, 450, 650), .9, pose_keypoints=_pose_points())
    geometry, rejection = pose_face_geometry(track, bgr.shape, FaceConfig())
    assert rejection is None and geometry is not None

    expected = copy_pose_face_opportunity(bgr, geometry)
    actual = copy_pose_face_opportunity(raw, geometry)

    assert expected is not None and actual is not None
    assert actual.frame_shape == expected.frame_shape
    np.testing.assert_array_equal(actual.crop, expected.crop)
    np.testing.assert_array_equal(actual.transform, expected.transform)
    np.testing.assert_array_equal(actual.alignment_crop, expected.alignment_crop)
    assert actual.score == expected.score


def test_deferred_alignment_keeps_rotated_and_clipped_source_footprints() -> None:
    frame = np.full((720, 1280, 3), 137, dtype=np.uint8)
    for angle in (-50, 0, 50):
        for offset in (-260, 0, 890):
            points = np.asarray(_pose_points(), dtype=np.float32)
            rotation = cv2.getRotationMatrix2D((320, 220), angle, 1.0)
            points[:, :2] = cv2.transform(points[None, :, :2], rotation)[0]
            points[:, 0] += offset
            track = PersonTrack(7, (0, 0, 1279, 719), .9, pose_keypoints=points)
            geometry, rejection = pose_face_geometry(track, frame.shape, FaceConfig())
            assert rejection is None and geometry is not None
            opportunity = copy_pose_face_opportunity(frame, geometry)
            assert opportunity is not None
            actual = materialize_pose_face(opportunity, FaceConfig(), estimate_pose=False)
            reference = cv2.warpAffine(frame, geometry.transform, (112, 112))
            difference = np.abs(actual.aligned.astype(float) - reference.astype(float))
            assert difference.max() <= 6
            assert difference.mean() < .2
            direct, rejection = pose_face_detection(frame, track, FaceConfig(), estimate_pose=False)
            assert rejection is None and direct is not None
            np.testing.assert_array_equal(actual.aligned, direct.aligned)
            np.testing.assert_array_equal(actual.source_landmarks, geometry.source_landmarks)


def test_tuple_pose_face_landmarks_match_full_array_conversion_exactly() -> None:
    rng = np.random.default_rng(180)
    for _ in range(300):
        original = rng.standard_normal((17, 3)).astype(np.float32)
        original[1, 0], original[2, 0] = original[2, 0], original[1, 0]
        rows = tuple(tuple(float(value) for value in point) for point in original)
        expected = np.asarray(rows, dtype=np.float32)[[1, 2, 0]]
        if expected[0, 0] > expected[1, 0]:
            expected[[0, 1]] = expected[[1, 0]]
        actual = _ordered_pose_eye_nose(rows)
        assert actual is not None
        np.testing.assert_array_equal(actual[0], expected[:, :2])
        np.testing.assert_array_equal(actual[1], expected[:, 2])
        from_array = _ordered_pose_eye_nose(original)
        assert from_array is not None
        np.testing.assert_array_equal(actual[0], from_array[0])
        np.testing.assert_array_equal(actual[1], from_array[1])


def test_pose_face_geometry_batch_preserves_scalar_order_and_values() -> None:
    tracks = [
        PersonTrack(7, (190, 150, 450, 650), .9, pose_keypoints=_pose_points()),
        PersonTrack(8, (190, 150, 450, 650), .9, pose_keypoints=_pose_points(.2)),
    ]
    profile = list(_pose_points())
    profile[0] = (390.0, 220.0, 0.95)
    tracks.append(
        PersonTrack(9, (190, 150, 450, 650), .9, pose_keypoints=tuple(profile))
    )
    mirrored = list(_pose_points())
    mirrored[1], mirrored[2] = mirrored[2], mirrored[1]
    tracks.append(
        PersonTrack(10, (190, 150, 450, 650), .9, pose_keypoints=tuple(mirrored))
    )
    calibration = PoseFaceCalibration(max_nose_offset_ratio=0.58)
    expected = [
        pose_face_geometry(track, (720, 1280, 3), FaceConfig(), calibration)
        for track in tracks
    ]
    actual = pose_face_geometries(
        tracks, (720, 1280, 3), FaceConfig(), calibration
    )

    assert [rejection for _geometry, rejection in actual] == [
        rejection for _geometry, rejection in expected
    ]
    for (actual_geometry, _), (expected_geometry, _) in zip(
        actual, expected, strict=True
    ):
        if expected_geometry is None:
            assert actual_geometry is None
            continue
        assert actual_geometry is not None
        assert actual_geometry.bbox == expected_geometry.bbox
        assert actual_geometry.confidence == expected_geometry.confidence
        assert actual_geometry.score == expected_geometry.score
        np.testing.assert_array_equal(
            actual_geometry.source_landmarks, expected_geometry.source_landmarks
        )
        np.testing.assert_array_equal(
            actual_geometry.landmarks, expected_geometry.landmarks
        )
        np.testing.assert_array_equal(
            actual_geometry.transform, expected_geometry.transform
        )


def test_native_pose_geometry_batch_rejects_custom_target() -> None:
    import pipeline.recognition.pose_face_crop as face

    tracks = [
        PersonTrack(
            track_id,
            (190, 150, 450, 650),
            .9,
            pose_keypoints=_pose_points(),
        )
        for track_id in range(4)
    ]
    custom_target = tuple(
        (x + 1.0, y) for x, y in face.DEFAULT_TARGET_EYE_NOSE
    )

    assert face._native_pose_face_geometries(
        tracks,
        (720, 1280, 3),
        PoseFaceCalibration(target_eye_nose=custom_target),
    ) is None


def test_mixed_keypoint_widths_keep_scalar_geometry_fallback(monkeypatch) -> None:
    from pipeline.recognition import native_pose_geometry
    points = _pose_points()
    wide = tuple(tuple(point) + (123.0,) for point in points)
    tracks = [PersonTrack(i, (190, 150, 450, 650), .9, pose_keypoints=wide if i == 0 else points) for i in range(4)]
    expected = [pose_face_geometry(track, (720, 1280, 3), FaceConfig()) for track in tracks]
    monkeypatch.setattr(native_pose_geometry, "solve_pose_geometry", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("ragged input must use scalar geometry")))
    actual = pose_face_geometries(tracks, (720, 1280, 3), FaceConfig())
    for (left, reason), (right, expected_reason) in zip(actual, expected, strict=True):
        assert reason == expected_reason
        assert left is not None and right is not None
        assert left.bbox == right.bbox and left.score == right.score
        np.testing.assert_array_equal(left.transform, right.transform)


def test_missing_face_confidence_exits_before_array_and_geometry(monkeypatch) -> None:
    import pipeline.recognition.pose_face_crop as face

    points = list(_pose_points(confidence=0.0))
    track = PersonTrack(7, (190, 150, 450, 650), .9, pose_keypoints=tuple(points))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("low-confidence joints must not allocate or fit geometry")

    monkeypatch.setattr(face, "_ordered_pose_eye_nose", forbidden)
    monkeypatch.setattr(face, "_solve_calibrated_pose", forbidden)
    assert pose_face_geometry(track, (720, 1280, 3), FaceConfig()) == (
        None, "Pose face keypoints below confidence"
    )


def test_three_point_solver_without_refinement_preserves_landmarks_and_pixels() -> None:
    rng = np.random.default_rng(481)
    frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    calibration = PoseFaceCalibration()
    for _ in range(300):
        x, y = rng.uniform(30, 900), rng.uniform(30, 600)
        eye_span = rng.uniform(21, 125)
        source = np.asarray([
            (x, y),
            (x + eye_span, y + rng.normal(0, 6)),
            (x + eye_span * .5 + rng.normal(0, 14),
             y + eye_span * .65 + rng.normal(0, 11)),
        ], dtype=np.float32)
        expected_transform, _ = cv2.estimateAffinePartial2D(
            source, calibration.target_points(), method=cv2.LMEDS,
        )
        actual = _solve_three_point_landmarks(source, calibration)
        assert actual is not None
        actual_transform, landmarks = actual
        expected_landmarks = cv2.transform(
            ADAFACE_LANDMARKS[None, :, :],
            cv2.invertAffineTransform(expected_transform),
        )[0].astype(np.float32)
        np.testing.assert_array_equal(landmarks, expected_landmarks)
        np.testing.assert_array_equal(
            cv2.warpAffine(frame, actual_transform, (112, 112)),
            cv2.warpAffine(frame, expected_transform, (112, 112)),
        )


def test_pose_face_detection_preserves_native_geometry() -> None:
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    track = PersonTrack(
        track_id=7,
        bbox=(190, 150, 450, 650),
        confidence=0.9,
        class_id=0,
        class_name="person",
        pose_keypoints=_pose_points(),
    )

    detection, rejection = pose_face_detection(frame, track, FaceConfig())

    assert rejection is None
    assert detection is not None
    assert detection.aligned.shape == (112, 112, 3)
    assert detection.crop.size > 0
    assert detection.bbox[0] >= 0
    assert detection.bbox[1] >= 0
    assert detection.bbox[2] <= frame.shape[1]
    assert detection.bbox[3] <= frame.shape[0]
    assert detection.landmarks.shape == (5, 2)


def test_pose_face_detection_rejects_weak_keypoints_before_alignment() -> None:
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    track = PersonTrack(
        track_id=7,
        bbox=(190, 150, 450, 650),
        confidence=0.9,
        class_id=0,
        class_name="person",
        pose_keypoints=_pose_points(confidence=0.2),
    )

    detection, rejection = pose_face_detection(
        frame,
        track,
        FaceConfig(),
        PoseFaceCalibration(min_keypoint_confidence=0.45),
    )

    assert detection is None
    assert rejection == "Pose face keypoints below confidence"


def test_pose_face_detection_requires_20px_raw_eye_span() -> None:
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    points = list(_pose_points())
    points[1] = (310.0, 205.0, 0.95)
    points[2] = (329.0, 205.0, 0.95)
    track = PersonTrack(7, (190, 150, 450, 650), 0.9, 0, "person", tuple(points))

    detection, rejection = pose_face_detection(frame, track, FaceConfig())

    assert detection is None
    assert rejection == "Pose eyes too close"

    points[2] = (330.0, 205.0, 0.95)
    track = PersonTrack(7, (190, 150, 450, 650), 0.9, 0, "person", tuple(points))
    detection, rejection = pose_face_detection(frame, track, FaceConfig())
    assert rejection is None
    assert detection is not None


def test_pose_face_detection_can_gate_profile_geometry() -> None:
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    points = list(_pose_points())
    points[0] = (390.0, 220.0, 0.95)
    track = PersonTrack(
        track_id=7,
        bbox=(190, 150, 450, 650),
        confidence=0.9,
        class_id=0,
        class_name="person",
        pose_keypoints=tuple(points),
    )

    detection, rejection = pose_face_detection(
        frame,
        track,
        FaceConfig(),
        PoseFaceCalibration(max_nose_offset_ratio=0.22),
    )

    assert detection is None
    assert rejection == "Pose nose offset exceeds frontal gate"


def test_pose_calibration_loads_and_predicts_five_landmarks(tmp_path) -> None:
    coefficients = np.zeros((7, 10), dtype=np.float64)
    coefficients[0, 0] = 1.0
    coefficients[1, 1] = 1.0
    coefficients[2, 2] = 1.0
    coefficients[3, 3] = 1.0
    coefficients[4, 4] = 1.0
    coefficients[5, 5] = 1.0
    coefficients[6, 6:] = 0.5
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps({"model": {"global_coefficients": coefficients.tolist()}}),
        encoding="utf-8",
    )

    calibration = PoseFaceCalibration.from_json(path)
    predicted = calibration.predict_landmarks(
        np.asarray([[285.0, 205.0], [355.0, 205.0], [320.0, 245.0]], dtype=np.float32),
        (190, 150, 450, 650),
    )

    assert predicted is not None
    assert predicted.shape == (5, 2)
    assert np.isfinite(predicted).all()


def test_pose_calibration_can_select_a_stream_specific_model(tmp_path) -> None:
    global_coefficients = np.zeros((7, 10), dtype=np.float64).tolist()
    stream_coefficients = np.zeros((7, 10), dtype=np.float64)
    stream_coefficients[6, 6:] = 2.0
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            {
                "model": {
                    "global_coefficients": global_coefficients,
                    "stream_coefficients": {"1": stream_coefficients.tolist()},
                }
            }
        ),
        encoding="utf-8",
    )

    calibration = PoseFaceCalibration.from_json(path)

    assert calibration.for_stream(0) is calibration
    stream_calibration = calibration.for_stream(1)
    assert stream_calibration is not calibration
    assert stream_calibration.landmark_coefficients == tuple(
        tuple(float(value) for value in row) for row in stream_coefficients
    )
