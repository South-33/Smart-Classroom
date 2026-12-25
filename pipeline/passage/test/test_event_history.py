from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pipeline.passage.dual_passage import DualPassageRuntime
from pipeline.passage.event_history import EVENT_HISTORY_LIMIT, events_since
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape


def _fusion():
    runtime = DualPassageRuntime.__new__(DualPassageRuntime)
    runtime.run_id = "history"
    runtime.track_pair = SimpleNamespace(_events=deque(maxlen=EVENT_HISTORY_LIMIT), _event_count=0)
    runtime.scene = SimpleNamespace(_events=deque(maxlen=EVENT_HISTORY_LIMIT), _event_count=0)
    runtime.flow = None
    runtime._tp_seen = runtime._sc_seen = 0
    runtime._pending_tp = []
    runtime._pending_sc = []
    runtime._pending_df = []
    runtime._df_cand = {"entry": None, "exit": None}
    runtime._tp_recent = deque(maxlen=120)
    runtime._sc_scores = deque(maxlen=300)
    runtime._df_scores = deque(maxlen=300)
    runtime._events = deque(maxlen=EVENT_HISTORY_LIMIT)
    runtime._event_count = 0
    runtime._sc_dedup_consumed = set()
    runtime.scene_solo_th = {"entry": .5, "exit": .5}
    runtime.scene_weak_pair_sc_th = {"entry": 2., "exit": 2.}
    runtime.pair_solo_th = {"entry": .5, "exit": .5}
    runtime.pair_corroborated_th = {"entry": .5, "exit": .5}
    runtime.scene_corroborate_th = {"entry": .5, "exit": .5}
    runtime.flow_corroborate_th = {"entry": 2., "exit": 2.}
    runtime.solo_dedup_window_ms = 1500.
    runtime.corroborate_window_ms = 1500.
    return runtime


@pytest.mark.parametrize("producer", ["scene", "track_pair"])
def test_fusion_preserves_only_the_confirming_tracks_through_attendance(producer, tmp_path):
    from pipeline.attendance.store import AttendanceStore, read_attendance_events
    from pipeline.runtime.passage_identity import PassageIdentityResolver

    runtime = _fusion()
    stream = getattr(runtime, producer)
    stream._events.append({
        "event_id": "support:1", "direction": "exit", "timestamp_ms": 1500., "probability": .9,
        "source": {"slot_id": "A", "track_id": 4, "camera_role": "inside",
                   "evidence_timestamp_ms": 1200., "identity_label": "not model evidence"},
        "arrival": {"camera_role": "outside", "evidence_timestamp_ms": 1800.},
    })
    stream._event_count = 1
    runtime._harvest_and_settle(4000., force_flush=True)
    event, = runtime._events
    assert "arrival" not in event
    assert "identity_label" not in event["source"]
    resolver = PassageIdentityResolver()
    resolver.observe("A", [SimpleNamespace(
        track_id=4, timestamp_ms=1180., decision_status="accepted",
        decision_label="Sample", decision_score=.93,
    )], now_ms=1200.)
    store = AttendanceStore(tmp_path / "attendance.sqlite")
    assert not store.record_passage(event)
    resolved = resolver.resolve_event(event)
    assert store.record_passage(resolved)
    assert not store.record_passage(resolved)
    assert store.flush() == 1
    row, = read_attendance_events(path=store.path)["events"]
    assert (row["identity_label"], row["kind"], row["track_id"]) == ("Sample", "exited", 4)


@pytest.mark.parametrize("producer", ["scene", "track_pair"])
def test_fusion_keeps_harvesting_after_multiple_history_wraps(producer):
    runtime = _fusion()
    source = getattr(runtime, producer)
    for i in range(600):
        source._event_count += 1
        source._events.append(dict(event_id=f"source:{i}", direction="entry",
                                   timestamp_ms=i * 5000., probability=.9))
        runtime._harvest_and_settle(i * 5000., force_flush=True)
        runtime._harvest_and_settle(i * 5000., force_flush=True)  # No duplicate harvest.
    assert runtime._event_count == 600
    assert len(runtime._events) == EVENT_HISTORY_LIMIT
    assert runtime._events[-1]["timestamp_ms"] == 599 * 5000.
    assert (runtime._sc_seen if producer == "scene" else runtime._tp_seen) == 600


def test_consumed_dedup_ids_expire_with_retained_events():
    runtime = _fusion()
    for i in range(600):
        runtime._emit(direction="entry", timestamp_ms=i * 5000., emitted_at_ms=i * 5000.,
                      probability=.9, evidence_ids=[], settlement="dual_track_solo")
        assert runtime._claim_emitted_for_sc("entry", i * 5000., 100., [])
        assert len(runtime._sc_dedup_consumed) <= EVENT_HISTORY_LIMIT
    assert runtime._sc_dedup_consumed == {e["event_id"] for e in runtime._events}


def test_delayed_harvest_uses_absolute_cursor_and_detects_missed_window():
    history = deque([{"id": i} for i in range(256, 512)], maxlen=256)
    assert [e["id"] for e in events_since(history, 512, 509)] == [509, 510, 511]
    assert events_since(history, 512, 512) == ()
    with pytest.raises(RuntimeError, match="overrun"):
        events_since(history, 512, 255)
    with pytest.raises(RuntimeError, match="reset"):
        events_since(history, 512, 513)


def test_offline_replay_preserves_every_event_from_a_bounded_runtime():
    class Runtime:
        settle_ms = 0

        def __init__(self):
            self.events = deque(maxlen=4)
            self.total = 0

        def observe_stream(self, **kwargs):
            pass

        def advance(self, timestamp_ms):
            self.events.append(dict(event_id=str(self.total)))
            self.total += 1

        def flush(self, timestamp_ms):
            self.advance(timestamp_ms)

        def snapshot(self):
            return dict(events=list(self.events), event_history_total=self.total)

    runtime = Runtime()
    tape = RuntimeTape(observations=(), camera_samples=tuple(
        CameraSample("A", "inside", i * 100., i) for i in range(600)))
    result = replay_runtime_tape(runtime, tape)
    assert len(runtime.events) == 4
    assert result["event_history_total"] == 601
    assert [e["event_id"] for e in result["events"]] == [str(i) for i in range(601)]


@pytest.mark.parametrize("invalid_time", [float("nan"), float("inf"), float("-inf")])
def test_replay_rejects_invalid_clocks_before_sending_work_to_the_runtime(invalid_time):
    runtime = Mock()
    tape = RuntimeTape(observations=(), camera_samples=(CameraSample("A", "inside", invalid_time, 0),))
    with pytest.raises(ValueError, match="sample time must be finite"):
        replay_runtime_tape(runtime, tape, advance_period_ms=100.0)
    with pytest.raises(ValueError, match="flush duration must be finite"):
        replay_runtime_tape(runtime, tape, flush_ms=invalid_time)
    assert runtime.mock_calls == []


def test_doorway_flow_decoder_bounds_history_without_resetting_lifetime_count():
    from pipeline.passage.doorway_flow import DoorwayFlowModel, DoorwayFlowRuntime

    runtime = DoorwayFlowRuntime(model=DoorwayFlowModel(
        tok_hidden=16, pool_heads=1, tcn_channels=16, dilations=(1, 2)))
    for i in range(600):
        runtime._score_hist["entry"] = deque([(i * 5000., .9)], maxlen=64)
        runtime._decode_peaks(i * 5000., force_flush=True)
    snapshot = runtime.snapshot()
    assert snapshot["event_history_total"] == 600
    assert len(snapshot["events"]) == EVENT_HISTORY_LIMIT
    assert snapshot["events"][-1]["event_id"].endswith(":600")
    assert snapshot["events"][-1]["status"] == "confirmed"
    assert snapshot["events"][-1]["confidence"] == snapshot["events"][-1]["probability"]


def test_dual_passage_does_not_forward_non_finite_clocks():
    runtime = _fusion()
    runtime.track_pair = Mock()
    runtime.scene = Mock()
    runtime.flow = Mock()
    runtime._last_advance_ms = 1_000.0
    runtime.sample_count = 0
    for invalid_time in (float("nan"), float("inf"), float("-inf")):
        runtime.advance(invalid_time)
        runtime.flush(invalid_time)
    assert all(not child.mock_calls for child in (runtime.track_pair, runtime.scene, runtime.flow))
    assert runtime.sample_count == 0


def test_dual_passage_emits_confirmed_status_and_confidence():
    runtime = DualPassageRuntime.__new__(DualPassageRuntime)
    runtime.run_id = "dual-status"
    runtime._events = deque(maxlen=EVENT_HISTORY_LIMIT)
    runtime._event_count = 0
    runtime._sc_dedup_consumed = set()

    runtime._emit(
        direction="entry",
        timestamp_ms=1_000.0,
        emitted_at_ms=1_500.0,
        probability=0.875,
        evidence_ids=["tp:1"],
        settlement="dual_corroborated",
    )
    event = runtime._events[-1]
    assert event["status"] == "confirmed"
    assert event["confidence"] == 0.875
    assert event["reason"] == "dual_corroborated"


def test_dual_passage_tracks_fusion_counts_and_recent_dropped():
    runtime = _fusion()
    runtime.scene_solo_th = {"entry": 0.75, "exit": 0.75}
    runtime.weak_pair_th = 0.25
    runtime.scene_solo_wait_ms = 2_000.0
    # Uncorroborated scene_crossing candidate below solo threshold -> dropped & logged.
    runtime.scene._events.append({
        "event_id": "sc:1",
        "direction": "entry",
        "timestamp_ms": 1_000.0,
        "confidence": 0.53,
    })
    runtime.scene._event_count = 1
    runtime._harvest_and_settle(5_000.0, force_flush=True)
    assert runtime._fusion_counts["sc_dropped"] == 1
    assert len(runtime._recent_dropped) == 1
    dropped = runtime._recent_dropped[0]
    assert dropped["source_model"] == "scene_crossing"
    assert dropped["direction"] == "entry"
    assert dropped["probability"] == 0.53
    assert dropped["reason"] == "uncorroborated"
