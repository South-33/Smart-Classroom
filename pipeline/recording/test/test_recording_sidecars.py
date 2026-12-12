from __future__ import annotations

import gzip
import json
from pathlib import Path

from pipeline.recording.sidecars import compress_samples_sidecar, loads_person_sample, open_jsonl_binary, open_jsonl_text, samples_path


def test_compress_samples_sidecar_updates_manifest_and_preserves_content(tmp_path):
    session = tmp_path / "20261208_120000_abcd1234"
    session.mkdir()
    payload = "\n".join(json.dumps({"sample_index": i, "tracks": {"A": {"tracks": []}}}) for i in range(400)) + "\n"
    (session / "samples.jsonl").write_text(payload, encoding="utf-8")
    manifest = {"state": "closed", "samples_file": "samples.jsonl", "payload_bytes": len(payload) + 1000}
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    saved = compress_samples_sidecar(session, min_bytes=1024)
    assert saved > 0
    assert not (session / "samples.jsonl").exists()
    assert (session / "samples.jsonl.gz").is_file()
    assert samples_path(session).name == "samples.jsonl.gz"
    updated = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    assert updated["samples_file"] == "samples.jsonl.gz"
    assert updated["payload_bytes"] == len(payload) + 1000 - saved
    with open_jsonl_text(samples_path(session)) as handle:
        assert handle.read() == payload
    # Second call is a no-op.
    assert compress_samples_sidecar(session, min_bytes=1024) == 0


def test_jsonl_openers_accept_plain_and_gzip(tmp_path: Path) -> None:
    payload = '{"sample_index":0}\n{"sample_index":1}\n'
    plain = tmp_path / "plain.jsonl"
    compressed = tmp_path / "compressed.jsonl.gz"
    plain.write_text(payload, encoding="utf-8")
    with gzip.open(compressed, "wt", encoding="utf-8") as handle:
        handle.write(payload)

    with open_jsonl_text(plain) as handle:
        assert handle.read() == payload
    with open_jsonl_text(compressed) as handle:
        assert handle.read() == payload

    for path in (plain, compressed):
        with open_jsonl_binary(path) as handle:
            offsets = []
            while True:
                offsets.append(handle.tell())
                line = handle.readline()
                if not line:
                    break
            handle.seek(offsets[1])
            assert handle.readline().decode("utf-8").strip() == '{"sample_index":1}'


def test_person_reader_handles_older_and_reordered_sidecars() -> None:
    a = {"tracks": [{"track_id": 1}]}
    b = {"tracks": [{"track_id": 2}]}
    output = {"events": [{"note": "synthetic test only"}]}
    for streams in (
        {"A": a, "B": b, "passage": output},
        {"A": a, "passage": output, "B": b},
        {"passage": output, "A": a, "B": b},
        {"A": a, "B": b, "passage": None},
    ):
        metadata = {"sample_index": 1, "A": {}, "B": {"detector_signal": {"usable": False}}}
        for source in ({**metadata, "tracks": streams}, {"tracks": streams, **metadata}):
            assert loads_person_sample(json.dumps(source)) == {**metadata, "tracks": {"A": a, "B": b}}


def test_blind_safe_sample_loader_strips_only_nested_passage_payload() -> None:
    row = {
        "sample_index": 3,
        "recorded_at_monotonic_ns": 123,
        "A": {"detector_signal": {"usable": True}},
        "tracks": {
            "A": {"frame_size": [100, 100], "tracks": [{"track_id": 7, "bbox": [1, 2, 3, 99]}]},
            "B": {"frame_size": [100, 100], "tracks": []},
            "passage": {
                "events": [{"reason": "nested { braces } and \\\"quotes\\\"", "scores": [1, 2, {"x": 3}]}],
                "huge": "x" * 5000,
            },
        },
    }
    decoded = loads_person_sample(json.dumps(row))

    assert decoded["sample_index"] == 3
    assert decoded["tracks"]["A"]["tracks"][0]["bbox"] == [1, 2, 3, 99]
    assert "passage" not in decoded["tracks"]
