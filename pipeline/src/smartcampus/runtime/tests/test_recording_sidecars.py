from __future__ import annotations

import gzip
from pathlib import Path

from smartcampus.runtime.recording_sidecars import (
    open_jsonl_binary,
    open_jsonl_text,
)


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
