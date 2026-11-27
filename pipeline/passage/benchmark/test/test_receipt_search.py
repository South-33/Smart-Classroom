import json
from pathlib import Path

import pytest

from pipeline.passage.benchmark.receipt_search import search, search_many


def write(directory: Path, name: str, **fields) -> None:
    (directory / name).write_text(json.dumps(fields), encoding="utf-8")


def test_finds_decisions_in_metadata_and_prioritizes_over_freeze(tmp_path: Path) -> None:
    write(tmp_path, "jamb-grouping-freeze.json", question="Jamb grouping")
    write(tmp_path, "earlier-result.json", kind="jamb_test", decision="rejected",
          reason="Grouping failed on a held family.")
    write(tmp_path, "unrelated.json", reason="Grouping failed",
          rows=[{"name": "jamb"}])
    result = search(tmp_path, "JAMB grouping", limit=1)
    assert result["scanned"] == 3
    assert result["matches"] == 2
    assert result["errors"] == []
    assert result["results"][0]["file"] == "earlier-result.json"
    assert result["results"][0]["decision"] == "rejected"
    assert result["results"][0]["evidence_field"] == "reason"


def test_reports_invalid_receipts_without_losing_valid_results(tmp_path: Path) -> None:
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    (tmp_path / "array.json").write_text("[]", encoding="utf-8")
    write(tmp_path, "test.json", decision={"outcome": "reject flow"},
          interpretation="x" * 600)
    result = search(tmp_path, "flow")
    assert result["scanned"] == 3
    assert result["matches"] == 1
    assert {error["file"] for error in result["errors"]} == {"bad.json", "array.json"}
    assert result["results"][0]["decision"] == "outcome reject flow"
    assert len(result["results"][0]["evidence"]) <= 450


@pytest.mark.parametrize(("query", "limit"), [("---", 10), ("flow", 0)])
def test_invalid_search_arguments(tmp_path: Path, query: str, limit: int) -> None:
    with pytest.raises(ValueError):
        search(tmp_path, query, limit=limit)


def test_batch_matches_single_searches_and_reads_each_file_once(tmp_path: Path, monkeypatch) -> None:
    write(tmp_path, "mask-result.json", decision="reject", reason="mask continuity failed")
    write(tmp_path, "flow-result.json", decision="pass", reason="flow continuity passed")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    queries = ["mask continuity", "flow", "missing", "flow"]
    expected = [search(tmp_path, q, limit=1) for q in queries]
    reads = []
    original = Path.read_text

    def counted(path, *args, **kwargs):
        reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    actual = search_many(tmp_path, queries, limit=1)
    assert len(reads) == len(set(reads)) == 3
    for query, found, prior in zip(queries, actual["queries"], expected, strict=True):
        assert found == {"query": query, "matches": prior["matches"], "results": prior["results"]}
        assert actual["errors"] == prior["errors"]


def test_batch_rejects_empty_queries(tmp_path: Path) -> None:
    for queries in ([], ["flow", "---"]):
        with pytest.raises(ValueError):
            search_many(tmp_path, queries)
