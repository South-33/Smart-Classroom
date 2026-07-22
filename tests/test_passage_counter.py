from __future__ import annotations

from smartcampus.passage_counter import (
    MAX_PASSAGE_HISTORY_SAMPLES,
    DoorPassageCounter,
    PassageCounterConfig,
)
from smartcampus.types import PersonTrack


def _track(track_id: int, bbox: tuple[int, int, int, int]) -> PersonTrack:
    return PersonTrack(track_id=track_id, bbox=bbox, confidence=0.9)


def test_passage_counter_counts_approach_then_near_disappearance_as_entry() -> None:
    counter = DoorPassageCounter(
        PassageCounterConfig(
            min_track_frames=5,
            lost_frames=2,
            near_area_fraction=0.08,
            min_final_area_fraction=0.08,
            min_progress_ratio=0.0,
            min_secondary_progress_ratio=0.0,
        )
    )
    boxes = [
        (500, 320, 620, 560),
        (470, 280, 650, 660),
        (420, 220, 720, 820),
        (330, 130, 860, 930),
        (240, 80, 1040, 944),
    ]
    events = []
    for frame_index, bbox in enumerate(boxes):
        events.extend(
            counter.update(
                tracks=[_track(1, bbox)],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )
    for frame_index in range(len(boxes), len(boxes) + 3):
        events.extend(
            counter.update(
                tracks=[],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )

    assert [event.direction for event in events] == ["entry"]
    assert events[0].confidence is not None
    assert 0.0 <= events[0].confidence <= 1.0


def test_passage_counter_counts_direct_approach_after_track_disappears() -> None:
    counter = DoorPassageCounter(
        PassageCounterConfig(
            min_track_frames=8,
            lost_frames=2,
            event_direction="entry",
        )
    )
    boxes = [
        (700, 420, 820, 740),
        (680, 410, 830, 760),
        (650, 395, 850, 790),
        (610, 380, 875, 820),
        (560, 360, 910, 850),
        (500, 340, 955, 880),
        (430, 320, 1010, 910),
        (350, 300, 1080, 940),
    ]
    events = []
    for frame_index, bbox in enumerate(boxes):
        events.extend(
            counter.update(
                tracks=[_track(1, bbox)],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )
    for frame_index in range(len(boxes), len(boxes) + 3):
        events.extend(
            counter.update(
                tracks=[],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )

    assert [event.direction for event in events] == ["entry"]
    assert events[0].frame_index == len(boxes) - 1


def test_passage_counter_ignores_approach_then_walk_away() -> None:
    counter = DoorPassageCounter(
        PassageCounterConfig(
            min_track_frames=6,
            lost_frames=2,
            near_area_fraction=0.08,
            min_final_area_fraction=0.08,
            min_progress_ratio=0.0,
            min_secondary_progress_ratio=0.0,
        )
    )
    boxes = [
        (500, 320, 620, 560),
        (470, 280, 650, 660),
        (420, 220, 720, 820),
        (470, 280, 650, 660),
        (500, 320, 620, 560),
        (530, 340, 610, 520),
    ]
    events = []
    for frame_index, bbox in enumerate(boxes):
        events.extend(
            counter.update(
                tracks=[_track(1, bbox)],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )
    events.extend(counter.flush())

    assert events == []
    assert counter.decisions[-1].direction is None


def test_passage_counter_counts_reverse_pattern_as_exit() -> None:
    counter = DoorPassageCounter(
        PassageCounterConfig(
            min_track_frames=5,
            lost_frames=2,
            near_area_fraction=0.08,
            min_final_area_fraction=0.08,
            min_progress_ratio=0.0,
            min_secondary_progress_ratio=0.0,
        )
    )
    boxes = [
        (240, 80, 1040, 944),
        (330, 130, 860, 930),
        (420, 220, 720, 820),
        (470, 280, 650, 660),
        (500, 320, 620, 560),
    ]
    events = []
    for frame_index, bbox in enumerate(boxes):
        events.extend(
            counter.update(
                tracks=[_track(1, bbox)],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )
    events.extend(counter.flush())

    assert [event.direction for event in events] == ["exit"]


def test_passage_counter_rejects_shrink_away_for_forced_entry_lane() -> None:
    counter = DoorPassageCounter(
        PassageCounterConfig(
            min_track_frames=5,
            lost_frames=2,
            near_area_fraction=0.08,
            min_final_area_fraction=0.08,
            min_progress_ratio=0.0,
            min_secondary_progress_ratio=0.0,
            event_direction="entry",
        )
    )
    boxes = [
        (240, 80, 1040, 944),
        (330, 130, 860, 930),
        (420, 220, 720, 820),
        (470, 280, 650, 660),
        (500, 320, 620, 560),
    ]
    events = []
    for frame_index, bbox in enumerate(boxes):
        events.extend(
            counter.update(
                tracks=[_track(1, bbox)],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )
    events.extend(counter.flush())

    assert events == []
    assert counter.decisions[-1].direction is None
    assert counter.decisions[-1].reason == "track shrank away from passage camera"


def test_passage_counter_rejects_small_sideways_track_loss() -> None:
    counter = DoorPassageCounter(
        PassageCounterConfig(
            min_track_frames=6,
            lost_frames=2,
            event_direction="entry",
            min_progress_ratio=0.0,
            min_secondary_progress_ratio=0.0,
        )
    )
    boxes = [
        (480, 330, 600, 650),
        (570, 325, 695, 655),
        (670, 320, 800, 660),
        (780, 315, 915, 665),
        (900, 310, 1040, 670),
        (1030, 305, 1175, 675),
    ]
    events = []
    for frame_index, bbox in enumerate(boxes):
        events.extend(
            counter.update(
                tracks=[_track(7, bbox)],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )
    for frame_index in range(len(boxes), len(boxes) + 3):
        events.extend(
            counter.update(
                tracks=[],
                frame_width=1280,
                frame_height=944,
                frame_index=frame_index,
                timestamp_ms=frame_index * 33.3,
            )
        )

    assert events == []
    assert counter.decisions[-1].direction is None
    assert counter.decisions[-1].peak_area < counter.config.min_final_area_fraction


def test_passage_counter_bounds_active_history_and_retires_lost_state() -> None:
    counter = DoorPassageCounter(PassageCounterConfig(min_track_frames=5, lost_frames=2))
    total = MAX_PASSAGE_HISTORY_SAMPLES + 37
    for frame_index in range(total):
        counter.update(
            tracks=[_track(9, (500, 320, 620, 560))],
            frame_width=1280,
            frame_height=944,
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.3,
        )

    state = counter.states[9]
    assert len(state.samples) == MAX_PASSAGE_HISTORY_SAMPLES
    assert state.sample_count_total == total
    assert state.samples[0].frame_index == total - MAX_PASSAGE_HISTORY_SAMPLES

    for frame_index in range(total, total + 3):
        counter.update(
            tracks=[],
            frame_width=1280,
            frame_height=944,
            frame_index=frame_index,
            timestamp_ms=frame_index * 33.3,
        )

    assert 9 not in counter.states
