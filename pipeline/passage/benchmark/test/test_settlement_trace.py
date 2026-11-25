import json

import pytest

from pipeline.passage.benchmark.settlement_trace import read_tape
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
