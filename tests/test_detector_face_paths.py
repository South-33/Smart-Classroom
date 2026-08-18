from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from smartcampus.types import MatchResult, PersonTrack
from pipeline.evaluation.face_paths import (
    Candidate,
    DetectorPerson,
    _attribution_record,
    _attach_batch_matches,
    _identity_usable_disagrees,
    _match_record,
    _new_path_stats,
    _person_tracks,
    _record_path_stats,
    _read_frame,
)


@pytest.mark.parametrize(
    ("scrfd_quality", "scrfd_target", "pose_quality", "pose_target", "expected"),
    [
        (True, True, True, False, True),
        (True, False, True, True, True),
        (True, True, True, True, False),
        (False, True, True, False, False),
        (True, False, False, True, False),
    ],
)
def test_disagreement_examples_focus_on_identity_usable_outcomes(
    scrfd_quality: bool,
    scrfd_target: bool,
    pose_quality: bool,
    pose_target: bool,
    expected: bool,
) -> None:
    assert _identity_usable_disagrees(
        scrfd_quality_pass=scrfd_quality,
        scrfd_target_accepted=scrfd_target,
        pose_quality_pass=pose_quality,
        pose_target_accepted=pose_target,
    ) is expected


def _pose_result(*, keypoint_rows: int = 1) -> SimpleNamespace:
    boxes = SimpleNamespace(
        data=np.asarray([[10.0, 20.0, 50.0, 100.0, 0.9, 0.0]], dtype=np.float32)
    )
    keypoints = SimpleNamespace(
        data=np.zeros((keypoint_rows, 17, 3), dtype=np.float32)
    )
    return SimpleNamespace(boxes=boxes, keypoints=keypoints)


def test_detector_only_tracks_preserve_box_keypoint_index() -> None:
    result = _pose_result()
    result.keypoints.data[0, 0] = (30.0, 35.0, 0.98)

    tracks = _person_tracks(result)

    assert len(tracks) == 1
    assert tracks[0].yolo_detection_index == 0
    assert tracks[0].track.track_id == 1
    assert tracks[0].track.bbox == (10, 20, 50, 100)
    assert tracks[0].track.pose_keypoints is not None
    assert tracks[0].track.pose_keypoints[0][:2] == (30.0, 35.0)
    assert tracks[0].track.pose_keypoints[0][2] == pytest.approx(0.98)


def test_detector_only_preserves_original_index_after_class_filtering() -> None:
    boxes = SimpleNamespace(
        data=np.asarray(
            [
                [1.0, 2.0, 5.0, 10.0, 0.9, 1.0],
                [10.0, 20.0, 50.0, 100.0, 0.8, 0.0],
                [20.0, 30.0, 60.0, 110.0, 0.7, 0.0],
            ],
            dtype=np.float32,
        )
    )
    keypoints = SimpleNamespace(
        data=np.zeros((3, 17, 3), dtype=np.float32)
    )
    keypoints.data[1, 0] = (11.0, 12.0, 0.8)
    keypoints.data[2, 0] = (21.0, 22.0, 0.7)

    tracks = _person_tracks(SimpleNamespace(boxes=boxes, keypoints=keypoints))

    assert [track.yolo_detection_index for track in tracks] == [1, 2]
    assert [track.track.pose_keypoints[0][0] for track in tracks] == [11.0, 21.0]


def test_detector_only_fails_on_mismatched_box_and_keypoint_rows() -> None:
    with pytest.raises(RuntimeError, match="mismatched box/keypoint counts"):
        _person_tracks(_pose_result(keypoint_rows=0))


class _FakeMatcher:
    identities = (("Phanith", (np.asarray([1.0, 0.0], dtype=np.float32),)),)

    def match(self, embedding: np.ndarray, threshold: float, backend_id: str) -> MatchResult:
        return MatchResult(
            best_label="Phanith",
            best_score=0.9,
            second_label="template-2",
            second_score=0.2,
            score_margin=0.7,
            accepted_label="Phanith",
            is_known=True,
            status="accepted",
        )


def _candidate(detection: object | None, *, quality_pass: bool = True) -> Candidate:
    return Candidate(
        path="pose",
        detection=detection,
        offset=(0, 0),
        rejection=None,
        record={"quality_pass": quality_pass},
    )


def test_batch_match_mapping_skips_missing_candidates_and_keeps_rejected_quality() -> None:
    first_detection = object()
    second_detection = object()
    candidates = [
        _candidate(first_detection, quality_pass=False),
        _candidate(None),
        _candidate(second_detection),
    ]
    observations = [
        SimpleNamespace(embedding=np.asarray([1.0, 0.0], dtype=np.float32)),
        SimpleNamespace(embedding=np.asarray([1.0, 0.0], dtype=np.float32)),
    ]

    _attach_batch_matches(
        candidates=candidates,
        detections=[first_detection, second_detection],
        observations=observations,
        matcher=_FakeMatcher(),
        match_threshold=0.5,
        target_label="Phanith",
        backend_id="fake",
        identity_margin_supported=False,
    )

    assert candidates[0].record["match"]["registry_accepted_as_target"] is True
    assert candidates[0].record["quality_pass"] is False
    assert candidates[1].record.get("match") is None
    assert candidates[2].record["match"]["registry_accepted_as_target"] is True


@pytest.mark.parametrize("observation_count", [1, 3])
def test_batch_match_mapping_fails_on_embedding_cardinality_mismatch(observation_count: int) -> None:
    detections = [object(), object()]
    candidates = [_candidate(detection) for detection in detections]
    observations = [
        SimpleNamespace(embedding=np.asarray([1.0, 0.0], dtype=np.float32))
        for _ in range(observation_count)
    ]

    with pytest.raises(RuntimeError, match="AdaFace embedding cardinality mismatch"):
        _attach_batch_matches(
            candidates=candidates,
            detections=detections,
            observations=observations,
            matcher=_FakeMatcher(),
            match_threshold=0.5,
            target_label="Phanith",
            backend_id="fake",
            identity_margin_supported=False,
        )


def test_match_record_nulls_non_identity_margin_for_single_label_registry() -> None:
    record = _match_record(
        _FakeMatcher().match(np.asarray([1.0, 0.0], dtype=np.float32), 0.5, "fake"),
        embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        matcher=_FakeMatcher(),
        target_label="Phanith",
        backend_id="fake",
        identity_margin_supported=False,
    )

    assert record["second_label"] is None
    assert record["second_score"] is None
    assert record["score_margin"] is None
    assert record["registry_target_score"] == pytest.approx(1.0)


def test_attribution_diagnostic_flags_face_center_in_multiple_person_boxes() -> None:
    detection = SimpleNamespace(bbox=(20, 20, 40, 40))
    persons = [
        DetectorPerson(0, PersonTrack(1, (0, 0, 60, 60), 0.9)),
        DetectorPerson(1, PersonTrack(2, (10, 10, 50, 50), 0.8)),
    ]

    attribution = _attribution_record(_candidate(detection), persons[0], persons)

    assert attribution["containing_yolo_detection_indices"] == [0, 1]
    assert attribution["face_center_inside_multiple_person_boxes"] is True
    assert attribution["ambiguous"] is True


def test_path_timing_includes_failed_face_attempts() -> None:
    stats = _new_path_stats()
    candidate = _candidate(None)
    candidate.record["detect_ms"] = 4.25
    candidate.rejection = "No face detected in track crop"

    _record_path_stats(stats, Counter(), candidate, "Phanith")

    assert stats["face_missing"] == 1
    assert stats["detect_ms"] == [4.25]


class _FakeCapture:
    def __init__(self) -> None:
        self.next_frame = 0

    def grab(self) -> bool:
        self.next_frame += 1
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        frame = np.asarray([[self.next_frame]], dtype=np.uint8)
        self.next_frame += 1
        return True, frame


def test_detector_only_reports_native_index_when_sampling() -> None:
    capture = _FakeCapture()

    ok, frame, frame_index, next_native_frame = _read_frame(capture, 3, 0)

    assert ok is True
    assert frame is not None
    assert frame_index == 2
    assert next_native_frame == 3
