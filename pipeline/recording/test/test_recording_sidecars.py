from __future__ import annotations

import gzip
import json
def test_compress_samples_sidecar_updates_manifest_and_preserves_content(tmp_path):
    from pipeline.recording.sidecars import compress_samples_sidecar, open_jsonl_text, samples_path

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
from pathlib import Path

from pipeline.recording.sidecars import open_jsonl_binary, open_jsonl_text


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
