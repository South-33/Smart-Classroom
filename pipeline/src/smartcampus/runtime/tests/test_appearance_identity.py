from __future__ import annotations

import numpy as np

from smartcampus.runtime.appearance_identity import AppearanceIdentityRecovery
from smartcampus.types import PersonTrack


BOX = (100, 50, 220, 350)


def _track(track_id: int, bbox: tuple[int, int, int, int] = BOX) -> PersonTrack:
    return PersonTrack(
        track_id=track_id,
        bbox=bbox,
        confidence=0.95,
        class_id=0,
        class_name="person",
    )


def _frame(
    colors: tuple[tuple[int, int, int], ...],
    bbox: tuple[int, int, int, int] = BOX,
) -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    height = y2 - y1
    for index, color in enumerate(colors):
        band_top = y1 + index * height // len(colors)
        band_bottom = y1 + (index + 1) * height // len(colors)
        frame[band_top:band_bottom, x1:x2] = color
    # A small stable texture makes the pixel cue useful as well as the color cue.
    for y in range(y1, y2, 16):
        stripe = frame[y : y + 3, x1:x2].astype(np.int16) + 25
        frame[y : y + 3, x1:x2] = np.clip(stripe, 0, 255).astype(np.uint8)
    return frame


ALICE = ((20, 30, 220), (30, 180, 30), (180, 40, 40))
BOB = ((180, 180, 20), (180, 20, 180), (20, 180, 180))


def _retire(
    recovery: AppearanceIdentityRecovery,
    *,
    track_id: int,
    label: str,
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] = BOX,
    timestamp_ms: float = 100.0,
) -> None:
    track = _track(track_id, bbox)
    recovery.note_active_tracks({track_id}, timestamp_ms=0.0)
    recovery.remember_verified(track, frame, timestamp_ms=0.0)
    recovery.retire_verified(
        track_id=track_id,
        label=label,
        bbox=bbox,
        timestamp_ms=timestamp_ms,
    )


def test_recovers_same_fixed_camera_appearance_as_provisional_link() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))

    replacement_box = (104, 52, 224, 352)
    replacement = _track(8, replacement_box)
    recovery.note_active_tracks({8}, timestamp_ms=180.0)
    link = recovery.recover(
        replacement,
        _frame(ALICE, replacement_box),
        timestamp_ms=180.0,
        blocked_labels=set(),
    )

    assert link is not None
    assert link.label == "Alice"
    assert link.source_track_id == 7
    assert link.confidence >= 0.86


def test_rejects_different_body_appearance() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))

    recovery.note_active_tracks({8}, timestamp_ms=180.0)
    assert (
        recovery.recover(
            _track(8),
            _frame(BOB),
            timestamp_ms=180.0,
            blocked_labels=set(),
        )
        is None
    )
    candidate = recovery.recovery_candidate(8, timestamp_ms=180.0)
    assert candidate is not None
    assert candidate.source_track_ids == (7,)


def test_geometry_candidate_evidence_expires_without_becoming_identity() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))
    recovery.note_active_tracks({8}, timestamp_ms=180.0)

    assert (
        recovery.recover(
            _track(8),
            _frame(BOB),
            timestamp_ms=180.0,
            blocked_labels=set(),
        )
        is None
    )
    assert recovery.recovery_candidate(8, timestamp_ms=1_300.0) is not None
    assert recovery.recovery_candidate(8, timestamp_ms=1_381.0) is None
    assert recovery.link(8, timestamp_ms=1_381.0) is None


def test_geometry_candidate_evidence_latches_across_transient_gate_misses() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))
    recovery.note_active_tracks({8}, timestamp_ms=180.0)

    # First establish the evidence-only pre-gate on a plausible replacement.
    assert (
        recovery.recover(
            _track(8),
            _frame(BOB),
            timestamp_ms=180.0,
            blocked_labels=set(),
        )
        is None
    )
    candidate = recovery.recovery_candidate(8, timestamp_ms=180.0)
    assert candidate is not None
    assert candidate.observed_at_ms == 180.0

    # A later frame can move outside the geometry gate before the 0.5 s engine
    # status publisher samples it. That must not erase an event that genuinely
    # occurred on the earlier frame.
    far_box = (420, 50, 540, 350)
    assert (
        recovery.recover(
            _track(8, far_box),
            _frame(BOB, far_box),
            timestamp_ms=220.0,
            blocked_labels=set(),
        )
        is None
    )
    assert recovery.recovery_candidate(8, timestamp_ms=700.0) == candidate

    # The identity search window can close too. Evidence still follows its own
    # short TTL and remains non-authoritative throughout.
    assert (
        recovery.recover(
            _track(8),
            _frame(BOB),
            timestamp_ms=1_250.0,
            blocked_labels=set(),
        )
        is None
    )
    assert recovery.recovery_candidate(8, timestamp_ms=1_300.0) == candidate
    assert recovery.recovery_candidate(8, timestamp_ms=1_381.0) is None


def test_geometry_candidate_evidence_clears_when_track_disappears() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))
    recovery.note_active_tracks({8}, timestamp_ms=180.0)
    assert (
        recovery.recover(
            _track(8),
            _frame(BOB),
            timestamp_ms=180.0,
            blocked_labels=set(),
        )
        is None
    )
    assert recovery.recovery_candidate(8, timestamp_ms=180.0) is not None

    recovery.note_active_tracks(set(), timestamp_ms=220.0)
    assert recovery.recovery_candidate(8, timestamp_ms=220.0) is None


def test_no_geometry_candidate_is_recorded_when_verified_label_is_unavailable() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))
    recovery.note_active_tracks({8}, timestamp_ms=180.0)

    assert (
        recovery.recover(
            _track(8),
            _frame(ALICE),
            timestamp_ms=180.0,
            blocked_labels={"Alice"},
        )
        is None
    )
    assert recovery.recovery_candidate(8, timestamp_ms=180.0) is None


def test_does_not_reuse_label_that_is_still_verified_on_an_active_track() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))

    recovery.note_active_tracks({8}, timestamp_ms=180.0)
    assert (
        recovery.recover(
            _track(8),
            _frame(ALICE),
            timestamp_ms=180.0,
            blocked_labels={"Alice"},
        )
        is None
    )


def test_rejects_appearance_match_when_two_labels_are_equally_plausible() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    appearance = _frame(ALICE)
    _retire(recovery, track_id=7, label="Alice", frame=appearance)
    _retire(recovery, track_id=9, label="Carol", frame=appearance, timestamp_ms=110.0)

    recovery.note_active_tracks({8}, timestamp_ms=180.0)
    assert (
        recovery.recover(
            _track(8),
            appearance,
            timestamp_ms=180.0,
            blocked_labels=set(),
        )
        is None
    )


def test_soft_label_is_unique_across_active_tracks() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    appearance = _frame(ALICE)
    _retire(recovery, track_id=7, label="Alice", frame=appearance)
    recovery.note_active_tracks({8, 9}, timestamp_ms=180.0)

    first = recovery.recover(
        _track(8),
        appearance,
        timestamp_ms=180.0,
        blocked_labels=set(),
    )
    second = recovery.recover(
        _track(9),
        appearance,
        timestamp_ms=180.0,
        blocked_labels=set(),
    )

    assert first is not None and first.label == "Alice"
    assert second is None

    # Once the first physical track disappears, its provisional reservation is
    # released and another plausible track may claim it.
    recovery.note_active_tracks({9}, timestamp_ms=320.0)
    transferred = recovery.recover(
        _track(9),
        appearance,
        timestamp_ms=320.0,
        blocked_labels=set(),
    )
    assert transferred is not None and transferred.label == "Alice"


def test_soft_link_expires_and_never_becomes_a_hard_identity_inside_recovery() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE))
    recovery.note_active_tracks({8}, timestamp_ms=180.0)
    link = recovery.recover(
        _track(8),
        _frame(ALICE),
        timestamp_ms=180.0,
        blocked_labels=set(),
    )
    assert link is not None
    assert recovery.link(8, timestamp_ms=2_600.0) is not None
    assert recovery.link(8, timestamp_ms=2_700.0) is None


def test_explicitly_retired_existing_track_can_retry_recovery_during_retired_ttl() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    frame = _frame(ALICE)
    track = _track(7)
    recovery.note_active_tracks({7}, timestamp_ms=0.0)
    recovery.remember_verified(track, frame, timestamp_ms=0.0)
    recovery.retire_verified(
        track_id=7,
        label="Alice",
        bbox=BOX,
        timestamp_ms=1_500.0,
    )

    # The first post-ambiguity view can still be contaminated by the
    # occluder. A failed attempt must not consume the only chance to restore
    # the short-lived provisional identity for this explicitly retired track.
    assert (
        recovery.recover(
            track,
            _frame(BOB),
            timestamp_ms=1_600.0,
            blocked_labels=set(),
        )
        is None
    )
    link = recovery.recover(
        track,
        frame,
        timestamp_ms=1_750.0,
        blocked_labels=set(),
    )

    assert link is not None
    assert link.label == "Alice"
    assert link.source_track_id == 7


def test_old_unknown_track_cannot_search_retired_appearance_without_same_track_retirement() -> None:
    recovery = AppearanceIdentityRecovery(enabled=True)
    _retire(recovery, track_id=7, label="Alice", frame=_frame(ALICE), timestamp_ms=1_500.0)
    old_unknown = _track(8)
    recovery.note_active_tracks({8}, timestamp_ms=0.0)

    assert (
        recovery.recover(
            old_unknown,
            _frame(ALICE),
            timestamp_ms=1_600.0,
            blocked_labels=set(),
        )
        is None
    )

