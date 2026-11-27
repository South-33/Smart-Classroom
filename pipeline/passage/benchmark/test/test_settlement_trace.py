import copy
import json

import pytest

from pipeline.passage.benchmark.settlement_trace import compare_replay, read_tape, _bound_record
from pipeline.passage.training.source_binding import sha256_file


def test_bound_tape_preserves_empty_tick_and_rejects_unbound_bytes(tmp_path):
    path = tmp_path / "tape.json"
    row = dict(slot_id="A", camera_role="inside", timestamp_ms=0., frame_index=0)
    payload = dict(schema_version=1, observations=[], boundaries=[],
                   censored_births=[], camera_samples=[row])
    path.write_text(json.dumps(payload))
    sha = sha256_file(path)
    assert read_tape(path, sha).camera_samples[0].frame_index == 0
    payload["observations"] = [dict(**row, actor_id="private")]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="hash"):
        read_tape(path, sha)
    with pytest.raises(ValueError, match="non-runtime"):
        read_tape(path, sha256_file(path))


def test_tape_rejects_observation_without_camera_tick(tmp_path):
    path = tmp_path / "tape.json"
    row = dict(slot_id="A", camera_role="inside", timestamp_ms=0., frame_index=0)
    path.write_text(json.dumps(dict(schema_version=1, boundaries=[], censored_births=[],
        camera_samples=[row], observations=[dict(row, frame_index=1)])))
    with pytest.raises(ValueError, match="clock"):
        read_tape(path, sha256_file(path))


def test_replay_parity_accepts_only_bijective_track_relabeling(tmp_path):
    samples = [dict(slot_id="A", camera_role="inside", timestamp_ms=float(i), frame_index=i)
               for i in range(3)]
    tape = dict(schema_version=1, camera_samples=samples, observations=[
        dict(samples[0], local_track_id=7, bbox=[0, 0, 20, 30]),
        dict(samples[1], local_track_id=7, bbox=[1, 0, 21, 30]),
        dict(samples[1], local_track_id=8, bbox=[30, 0, 50, 30])],
        boundaries=[dict(samples[2], local_track_id=7, kind="retired")],
        censored_births=[["A", 7]])
    events = [dict(direction="exit", timestamp_ms=1., source=dict(slot_id="A", track_id=7),
                   arrival=dict(slot_id="A", track_id=8))]

    def record(name, data, emitted=events, scores=None):
        p = tmp_path / (name + ".json")
        p.write_text(json.dumps(data))
        return dict(tape_path=str(p), tape_sha256=sha256_file(p), events=emitted,
                    scores={"tp": 1} if scores is None else scores)

    a = record("original", tape)
    changed = copy.deepcopy(tape)
    ids = {7: 21, 8: 19}
    for row in changed["observations"] + changed["boundaries"]:
        row["local_track_id"] = ids[row["local_track_id"]]
    changed["censored_births"][0][1] = 21
    emitted = copy.deepcopy(events)
    emitted[0]["source"]["track_id"] = 21
    emitted[0]["arrival"]["track_id"] = 19
    b = record("renamed", changed, emitted)
    result = compare_replay(a, b)
    assert result["equal"] and not result["exact_tape_hash"] and not result["exact_events"]
    assert compare_replay(a, a)["equal"]
    for name, mutate, expected in [
        ("merge", lambda t: t["observations"][2].update(local_track_id=21), "track_bijection[2]"),
        ("split", lambda t: t["observations"][1].update(local_track_id=22), "track_bijection[1]"),
        ("box", lambda t: t["observations"][1].update(bbox=[2, 0, 21, 30]), "observations[1]"),
        ("clock", lambda t: t["camera_samples"].pop(), "camera_samples"),
        ("boundary", lambda t: t["boundaries"].clear(), "boundaries"),
        ("birth", lambda t: t["censored_births"].clear(), "censored_births"),
        ("unmapped", lambda t: t["boundaries"][0].update(local_track_id=99), "unmapped_lifecycle_track"),
    ]:
        trial = copy.deepcopy(changed)
        mutate(trial)
        report = compare_replay(a, record(name, trial, emitted))
        assert not report["equal"] and report["difference"] == expected
    wrong = copy.deepcopy(emitted)
    wrong[0]["arrival"]["track_id"] = 21
    assert compare_replay(a, record("wrong_event", changed, wrong))["difference"] == "events"
    wrong[0]["arrival"]["track_id"] = 99
    assert compare_replay(a, record("unknown_event", changed, wrong))["difference"] == "events[0].arrival.unmapped_track"
    assert compare_replay(a, record("wrong_score", changed, emitted, {"tp": 0}))["difference"] == "scores"


def test_bound_record_rejects_changed_bytes(tmp_path):
    p = tmp_path / "record.json"
    p.write_text("{}")
    digest = sha256_file(p)
    assert _bound_record(p, digest) == {}
    p.write_text("[]")
    with pytest.raises(ValueError, match="record hash"):
        _bound_record(p, digest)
