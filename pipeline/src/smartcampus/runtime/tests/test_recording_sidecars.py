from __future__ import annotations

import gzip
from pathlib import Path

from smartcampus.runtime.recording_sidecars import (
    compress_closed_jsonl,
    open_jsonl_binary,
    open_jsonl_text,
)


def test_compress_closed_jsonl_is_lossless_and_deterministic(tmp_path: Path) -> None:
    payload = "".join(f'{{"sample_index":{index},"value":"same"}}\n' for index in range(100))
    source = tmp_path / "samples.jsonl"
    source.write_text(payload, encoding="utf-8")
    source_bytes = source.read_bytes()

    result = compress_closed_jsonl(source)
    compressed = tmp_path / "samples.jsonl.gz"

    assert result["codec"] == "gzip"
    assert result["uncompressed_bytes"] == len(source_bytes)
    assert result["compressed_bytes"] == compressed.stat().st_size
    assert not source.exists()
    with gzip.open(compressed, "rb") as handle:
        assert handle.read() == source_bytes

    first_bytes = compressed.read_bytes()
    compressed.unlink()
    source.write_text(payload, encoding="utf-8")
    compress_closed_jsonl(source)
    assert compressed.read_bytes() == first_bytes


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

    with open_jsonl_binary(compressed) as handle:
        offsets = []
        while True:
            offsets.append(handle.tell())
            line = handle.readline()
            if not line:
                break
        handle.seek(offsets[1])
        assert handle.readline().decode("utf-8").strip() == '{"sample_index":1}'
