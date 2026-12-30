from __future__ import annotations

import numpy as np

from pipeline.recording.publish import RecordingPublishItem
from pipeline.recording.recorder import RECORDING_TRACK_FIELDS
from pipeline.recording.writer import _compact_tracks_30fps_list
from pipeline.runtime.appearance import attach_track_appearance, extract_clothing_appearance
from pipeline.runtime.types import PersonTrack


def test_extract_clothing_appearance_separates_upper_and_lower_colors() -> None:
    # Blue shirt (BGR 200,40,30) in upper torso, dark neutral pants (BGR 30,30,30) in lower
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    # Person bbox [400, 100, 600, 600] -> upper y=[210..360], lower y=[380..520]
    frame[200:370, 440:560] = (200, 40, 30)  # vivid blue in BGR
    frame[370:540, 440:560] = (30, 30, 30)   # dark gray pants

    app = extract_clothing_appearance(frame, (400, 100, 600, 600))
    assert app is not None
    assert set(app.keys()) == {"u", "l", "s"}
    # Blue in OpenCV Lab has b < 128; dark gray has L < 50 and a/b near 128
    assert app["u"][2] < 100
    assert app["l"][0] < 50
    assert abs(app["l"][1] - 128) <= 3
    assert abs(app["l"][2] - 128) <= 3
    assert app["s"] == [0, 0, 0]


def test_extract_clothing_appearance_uses_pose_keypoints_when_present() -> None:
    frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
    # Put red shirt (BGR 20,20,210) specifically inside pose torso [500..580, 220..360]
    frame[220:360, 500:580] = (20, 20, 210)
    kps = [[0.0, 0.0, 0.0] for _ in range(17)]
    kps[5] = [490.0, 210.0, 0.9]   # L shoulder
    kps[6] = [590.0, 210.0, 0.9]   # R shoulder
    kps[11] = [500.0, 370.0, 0.9]  # L hip
    kps[12] = [580.0, 370.0, 0.9]  # R hip

    app = extract_clothing_appearance(frame, (300, 100, 700, 600), pose_keypoints=kps)
    assert app is not None
    # Vivid red in OpenCV Lab has a > 160
    assert app["u"][1] > 160


def test_attach_and_recording_serialization_preserve_appearance() -> None:
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    track = PersonTrack(track_id=7, bbox=(200, 80, 320, 420), confidence=0.92)
    attach_track_appearance(frame, [track])
    assert track.appearance is not None
    assert "appearance" in RECORDING_TRACK_FIELDS

    item = RecordingPublishItem(
        slot_id="A",
        frame_index=1,
        captured_at=10.0,
        frame=frame,
        source_frame_size=(640, 480),
        snapshots=(),
        person_tracks=(track,),
    )
    payloads = item.track_payloads()
    assert payloads[0]["appearance"] == track.appearance
    compact = item.compact_track_snapshot()
    assert compact["tracks"][0]["appearance"] == track.appearance
    compacted_30 = _compact_tracks_30fps_list(compact["tracks"])
    assert compacted_30[0]["appearance"] == track.appearance


def test_extract_clothing_appearance_handles_tiny_or_missing_frame() -> None:
    assert extract_clothing_appearance(None, (0, 0, 100, 100)) is None
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert extract_clothing_appearance(frame, (10, 10, 12, 12)) is None
