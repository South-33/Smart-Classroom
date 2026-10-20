from __future__ import annotations

import hashlib
import json

import pytest

from pipeline.recognition.label_audit import audit_labels, main, record_labels


def _packet(tmp_path):
    source = tmp_path / "supplied-input.json"
    source.write_text("frozen metadata", encoding="utf-8")
    packet = tmp_path / "packet"
    packet.mkdir()
    items = [{"item_id": f"item-{index}", "group_id": group,
              "source_sha256": hashlib.sha256(str(index).encode()).hexdigest()}
             for index, group in enumerate(("group-a", "group-a", "group-b", "group-b"))]
    (packet / "manifest.json").write_text(json.dumps({"version": 1, "items": items,
        "sources": {"../supplied-input.json": hashlib.sha256(source.read_bytes()).hexdigest()}}), encoding="utf-8")
    return packet


def test_supplied_labels_resume_correct_and_keep_unknowns_unresolved(tmp_path, monkeypatch, capsys):
    packet = _packet(tmp_path)
    assert audit_labels(packet)["review_status"] == "unreviewed"
    answers = iter(("A", "?", "q"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    record_labels(packet)
    partial = audit_labels(packet)
    assert partial["labeled_items"] == 1 and partial["unknown_items"] == 1
    assert partial["review_status"] == "partial"
    assert partial["pending_items"] == ["item-2", "item-3"]
    assert partial["complete_single_label_groups"] == 0
    assert partial["mixed_groups"] == [] and partial["labels_in_multiple_groups"] == []
    answers = iter(("A", "B"))
    record_labels(packet)
    result = audit_labels(packet)
    assert result["mixed_groups"] == [{"group_id": "group-b", "labels": ["A", "B"], "unresolved_items": 0}]
    assert result["labels_in_multiple_groups"] == [{"label": "A", "group_ids": ["group-a", "group-b"]}]
    assert result["labeled_items"] == 3 and result["unknown_items"] == 1 and result["pending_items"] == []
    answers = iter(("A",))
    monkeypatch.setattr("sys.argv", ["label_audit", "record", str(packet), "item-1"])
    main()
    saved = json.loads((packet / "report.json").read_text())
    assert saved["complete_single_label_groups"] == 1 and saved["unknown_items"] == 0
    assert saved["labeled_items"] == 4
    assert saved["review_status"] == "complete"
    assert len((packet / "labels.jsonl").read_text().splitlines()) == 4
    assert "group-a" not in capsys.readouterr().out
    assert not list(packet.glob(".*"))


def test_label_bindings_reject_changed_sources_manifest_and_progress(tmp_path, monkeypatch):
    packet = _packet(tmp_path)
    answers = iter(("A", "q"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    record_labels(packet)
    original = (packet / "labels.jsonl").read_text()
    (packet / "labels.jsonl").write_text(original * 2)
    with pytest.raises(ValueError, match="repeated"):
        audit_labels(packet)
    (packet / "labels.jsonl").write_text(original)
    manifest = packet / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="bindings"):
        audit_labels(packet)
    (tmp_path / "supplied-input.json").write_text("changed metadata")
    with pytest.raises(ValueError, match="source file changed"):
        audit_labels(packet)


def test_entry_rejects_manifest_changes_before_saving(tmp_path, monkeypatch):
    packet = _packet(tmp_path)
    def changed(_prompt):
        manifest = packet / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        return "A"
    monkeypatch.setattr("builtins.input", changed)
    with pytest.raises(ValueError, match="changed during entry"):
        record_labels(packet)
    assert not (packet / "labels.jsonl").exists()
