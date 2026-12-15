from __future__ import annotations

import math
import numpy as np

from pipeline.attendance.store import merge_attendance_evidence


def test_merge_attendance_evidence_rejects_nonfinite_timestamps_without_breaking_order_or_dedup() -> None:
    journal = [
        {"event_id": "j1", "kind": "seen_inside", "subject_id": "alice", "occurred_at": 10.0},
        {"event_id": "j2", "kind": "seen_inside", "subject_id": "alice", "occurred_at": float("nan")},
        {"event_id": "j3", "kind": "seen_inside", "subject_id": "alice", "occurred_at": 5.0},
        {"event_id": "j4", "kind": "seen_inside", "subject_id": "alice", "occurred_at": float("inf")},
    ]
    recording = [
        {"event_id": "r1", "kind": "seen_inside", "subject_id": "alice", "occurred_at": 5.5},
        {"event_id": "r2", "kind": "seen_inside", "subject_id": "alice", "occurred_at": 10.5},
        {"event_id": "r3", "kind": "seen_inside", "subject_id": "alice", "occurred_at": 20.0},
    ]

    merged = merge_attendance_evidence(journal, recording)
    ids = [e["event_id"] for e in merged]
    assert "r1" not in ids
    assert "r2" not in ids
    assert "r3" in ids

    finite_times = [
        float(e["occurred_at"])
        for e in merged
        if isinstance(e.get("occurred_at"), (int, float)) and math.isfinite(float(e["occurred_at"]))
    ]
    assert finite_times == sorted(finite_times)
    assert finite_times == [5.0, 10.0, 20.0]


def test_merge_attendance_evidence_randomized_invariants() -> None:
    rng = np.random.default_rng(404)
    kinds = ("seen_inside", "seen_outside", "entered", "exited")
    subjects = ("alice", "bob", "carol")

    for _ in range(100):
        journal = []
        recording = []
        for i in range(int(rng.integers(0, 15))):
            kind = str(rng.choice(kinds))
            t = (
                float(rng.choice([rng.uniform(0, 30), float("nan"), float("inf")]))
                if i % 7 == 0
                else float(rng.uniform(0, 30))
            )
            ev = {
                "event_id": f"j{i}",
                "kind": kind,
                "subject_id": str(rng.choice(subjects)),
                "occurred_at": t,
            }
            if kind in {"entered", "exited"}:
                ev["passage_event_id"] = f"p{int(rng.integers(0, 6))}"
            journal.append(ev)
        for i in range(int(rng.integers(0, 15))):
            kind = str(rng.choice(kinds))
            ev = {
                "event_id": f"r{i}",
                "kind": kind,
                "subject_id": str(rng.choice(subjects)),
                "occurred_at": float(rng.uniform(0, 30)),
            }
            if kind in {"entered", "exited"}:
                ev["passage_event_id"] = f"p{int(rng.integers(0, 6))}"
            recording.append(ev)

        merged = merge_attendance_evidence(journal, recording)

        merged_ids = {e["event_id"] for e in merged}
        for j in journal:
            assert j["event_id"] in merged_ids

        finite_times = [
            float(e["occurred_at"])
            for e in merged
            if isinstance(e.get("occurred_at"), (int, float)) and math.isfinite(float(e["occurred_at"]))
        ]
        assert finite_times == sorted(finite_times)

        merged_again = merge_attendance_evidence(merged, recording)
        assert [e["event_id"] for e in merged_again] == [e["event_id"] for e in merged]

        journal_pids = {str(e["passage_event_id"]) for e in journal if e.get("passage_event_id")}
        for e in merged:
            if e["event_id"].startswith("r") and e.get("passage_event_id"):
                assert str(e["passage_event_id"]) not in journal_pids
