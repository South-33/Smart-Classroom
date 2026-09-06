from __future__ import annotations

from pipeline.validation.experiments.passage_research.archival_recording_corpus import build_corpus


def _recording(
    session_id: str,
    *,
    group: str | None,
    started_at: str,
    fps: float,
    peak: int,
    events: list[dict] | None = None,
) -> dict:
    return {
        "session_id": session_id,
        "event_group_id": group,
        "retention_class": "event" if group else "background",
        "started_at": started_at,
        "finished_at": None,
        "duration_seconds": 10.0,
        "target_fps": fps,
        "paired_samples": int(fps * 10),
        "dropped_pairs": 0,
        "peak_people": peak,
        "has_people": peak > 0,
        "playable": True,
        "health_reasons": [],
        "passage_events": events or [],
    }


def _event(event_id: str, direction: str, status: str, confidence: float, at_seconds: float) -> dict:
    return {
        "event_id": event_id,
        "direction": direction,
        "status": status,
        "confidence": confidence,
        "at_seconds": at_seconds,
        "source_camera": "A",
        "arrival_camera": "B" if status == "confirmed" else None,
    }


def test_event_ids_are_scoped_to_event_group() -> None:
    corpus = build_corpus(
        [
            {
                "recordings": [
                    _recording(
                        "s1",
                        group="g1",
                        started_at="2026-09-01T00:00:00+00:00",
                        fps=15,
                        peak=2,
                        events=[_event("passage-0", "entry", "confirmed", 0.95, 2.0)],
                    ),
                    _recording(
                        "s2",
                        group="g2",
                        started_at="2026-09-01T01:00:00+00:00",
                        fps=15,
                        peak=2,
                        events=[_event("passage-0", "exit", "confirmed", 0.95, 2.0)],
                    ),
                ]
            }
        ]
    )
    assert corpus["summary"]["footage_backed_weak_events"] == 2
    assert {row["weak_event_key"] for row in corpus["events"]} == {
        "g1::passage-0",
        "g2::passage-0",
    }


def test_consistent_confirmed_high_rate_event_is_only_replay_priority() -> None:
    event = _event("passage-7", "entry", "confirmed", 0.93, 3.0)
    corpus = build_corpus(
        [
            {
                "recordings": [
                    _recording(
                        "s1",
                        group="g1",
                        started_at="2026-09-01T00:00:00+00:00",
                        fps=15,
                        peak=4,
                        events=[event],
                    )
                ]
            }
        ]
    )
    row = corpus["events"][0]
    assert row["weak_label_tier"] == "high_confidence_replay_priority"
    assert row["truth_eligible_without_video_review"] is False
    assert row["video_review_required_for_truth"] is True
    assert row["review_reasons"] == []


def test_low_rate_or_unconfirmed_event_requires_review() -> None:
    corpus = build_corpus(
        [
            {
                "recordings": [
                    _recording(
                        "s1",
                        group="g1",
                        started_at="2026-09-01T00:00:00+00:00",
                        fps=5,
                        peak=3,
                        events=[_event("passage-4", "exit", "expired", 0.98, 2.0)],
                    )
                ]
            }
        ]
    )
    row = corpus["events"][0]
    assert row["weak_label_tier"] == "manual_review"
    assert "old_production_not_confirmed" in row["review_reasons"]
    assert "event_local_cadence_below_10fps" in row["review_reasons"]


def test_inconsistent_same_group_event_requires_review() -> None:
    corpus = build_corpus(
        [
            {
                "recordings": [
                    _recording(
                        "s1",
                        group="g1",
                        started_at="2026-09-01T00:00:00+00:00",
                        fps=15,
                        peak=2,
                        events=[_event("passage-9", "entry", "confirmed", 0.94, 5.0)],
                    ),
                    _recording(
                        "s2",
                        group="g1",
                        started_at="2026-09-01T00:00:04.800+00:00",
                        fps=15,
                        peak=2,
                        events=[_event("passage-9", "exit", "confirmed", 0.94, 0.2)],
                    ),
                ]
            }
        ]
    )
    row = corpus["events"][0]
    assert row["weak_label_tier"] == "manual_review"
    assert "inconsistent_old_production_payload" in row["review_reasons"]


def test_people_without_passage_are_kept_as_negative_review_pool() -> None:
    corpus = build_corpus(
        [
            {
                "recordings": [
                    _recording(
                        "s1",
                        group=None,
                        started_at="2026-09-01T00:00:00+00:00",
                        fps=15,
                        peak=6,
                    )
                ]
            }
        ]
    )
    pool = corpus["people_without_passage_review_pool"]
    assert len(pool) == 1
    assert pool[0]["max_peak_people"] == 6
    assert pool[0]["review_reason"].startswith("people_visible_without")
