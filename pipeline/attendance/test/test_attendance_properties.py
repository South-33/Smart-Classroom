import math
from random import Random

from pipeline.attendance.store import AttendanceStore, merge_attendance_evidence, read_attendance_events


def test_bad_clocks_do_not_poison_heartbeat_passage_dedup_or_flush(tmp_path) -> None:
    store = AttendanceStore(tmp_path / "attendance.sqlite3")
    presence = dict(label="A", camera_role="inside", confidence=math.nan)
    passage = dict(event_id="p", status="confirmed", direction="entry", identity_label="A",
                   confidence=math.inf, arrival={"track_id": 2**63})
    for bad in (math.nan, math.inf, -math.inf, 10**400, "bad", None):
        assert not store.record_presence(**presence, timestamp_ms=bad, track_id=1)
        assert not store.record_passage(dict(passage, timestamp_ms=bad))
    assert not store.record_presence(**presence, timestamp_ms=1, track_id=2**63)
    assert store.record_presence(**presence, timestamp_ms=1, track_id=1)
    assert store.record_passage(dict(passage, timestamp_ms=2))
    assert store.flush() == 2
    events = read_attendance_events(path=store.path)["events"]
    assert [(e["kind"], e["confidence"], e["track_id"]) for e in events] == [
        ("seen_inside", None, 1), ("entered", None, None),
    ]


def test_invalid_journal_times_sort_last_without_affecting_presence_dedup() -> None:
    def seen(event_id, time):
        return dict(event_id=event_id, kind="seen_inside", subject_id="alice", occurred_at=time)

    journal = [seen("j1", 10), seen("j2", math.nan), seen("j3", 5), seen("j4", math.inf)]
    recording = [seen("r1", 5.5), seen("r2", 10.5), seen("r3", 20)]
    merged = merge_attendance_evidence(journal, recording)
    assert [e["event_id"] for e in merged] == ["j3", "j1", "r3", "j2", "j4"]


def test_merge_attendance_evidence_randomized_invariants() -> None:
    rng = Random(404)

    def events(prefix):
        for i in range(rng.randrange(15)):
            kind = rng.choice(("seen_inside", "seen_outside", "entered", "exited"))
            t = rng.uniform(0, 30)
            if prefix == "j" and i % 7 == 0:
                t = rng.choice((t, math.nan, math.inf))
            event = dict(event_id=f"{prefix}{i}", kind=kind, occurred_at=t,
                         subject_id=rng.choice(("alice", "bob", "carol")))
            if kind in {"entered", "exited"}:
                event["passage_event_id"] = f"p{rng.randrange(6)}"
            yield event

    for _ in range(100):
        journal, recording = list(events("j")), list(events("r"))
        merged = merge_attendance_evidence(journal, recording)
        ids = [e["event_id"] for e in merged]
        assert {e["event_id"] for e in journal} <= set(ids)
        times = [e["occurred_at"] for e in merged if math.isfinite(e["occurred_at"])]
        assert times == sorted(times)
        assert [e["event_id"] for e in merge_attendance_evidence(merged, recording)] == ids
        journal_pids = {e["passage_event_id"] for e in journal if "passage_event_id" in e}
        recovered = [e["passage_event_id"] for e in merged
                     if e["event_id"].startswith("r") and "passage_event_id" in e]
        assert not journal_pids.intersection(recovered)
        assert len(set(recovered)) == len(recovered)
