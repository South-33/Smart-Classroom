from __future__ import annotations

import hashlib
import json

import pytest

from pipeline.recognition.label_audit import audit_labels, import_review, main, record_labels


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
    unreviewed = audit_labels(packet)
    assert unreviewed["review_status"] == "unreviewed"
    assert unreviewed["crop_pair_join_precision"] is None
    assert unreviewed["same_label_crop_pair_recall"] is None
    assert not any(unreviewed["labeled_crop_pairs"].values())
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
    assert result["labeled_crop_pairs"] == {"same_label_joined": 0, "same_label_separated": 1,
                                            "different_labels_joined": 1, "different_labels_separated": 1}
    assert result["crop_pair_join_precision"] == result["same_label_crop_pair_recall"] == 0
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


def test_predictions_score_new_groups_without_relabeling_or_changing_packet(tmp_path, monkeypatch):
    packet = _packet(tmp_path)
    answers = iter(("A", "A", "B", "B"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    record_labels(packet)
    before = {p.name: p.read_bytes() for p in packet.iterdir()}
    original = audit_labels(packet)
    assert original["mixed_groups"] == []
    assert original["labeled_crop_pairs"] == {"same_label_joined": 2, "same_label_separated": 0,
                                              "different_labels_joined": 0, "different_labels_separated": 4}
    assert original["crop_pair_join_precision"] == original["same_label_crop_pair_recall"] == 1
    items = json.loads((packet / "manifest.json").read_bytes())["items"]
    merged = [{**item, "group_id": "new-group"} for item in items]
    report = audit_labels(packet, assignments=merged)
    assert report["assignment_basis"] == "current_predictions"
    assert report["groups"] == 1
    assert report["mixed_groups"] == [{"group_id": "new-group", "labels": ["A", "B"], "unresolved_items": 0}]
    assert report["assignments_sha256"] != original["assignments_sha256"]
    assert report["labeled_crop_pairs"] == {"same_label_joined": 2, "same_label_separated": 0,
                                            "different_labels_joined": 4, "different_labels_separated": 0}
    assert report["crop_pair_join_precision"] == pytest.approx(1 / 3)
    assert report["same_label_crop_pair_recall"] == 1
    assert audit_labels(packet, assignments=list(reversed(merged))) == report
    split = audit_labels(packet, assignments=[{**item, "group_id": item["item_id"]} for item in items])
    assert len(split["labels_in_multiple_groups"]) == 2
    assert split["labeled_crop_pairs"] == {"same_label_joined": 0, "same_label_separated": 2,
                                           "different_labels_joined": 0, "different_labels_separated": 4}
    assert split["crop_pair_join_precision"] is None
    assert split["same_label_crop_pair_recall"] == 0
    assert {p.name: p.read_bytes() for p in packet.iterdir()} == before


@pytest.mark.parametrize("change", ["missing", "extra", "repeated", "pixels", "empty_group"])
def test_predictions_require_exact_complete_source_bindings(tmp_path, change):
    packet = _packet(tmp_path)
    items = json.loads((packet / "manifest.json").read_bytes())["items"]
    if change == "missing":
        items.pop()
    elif change == "extra":
        items.append({**items[0], "item_id": "unreviewed-source"})
    elif change == "repeated":
        items.append(items[0])
    elif change == "pixels":
        items[0]["source_sha256"] = "f" * 64
    else:
        items[0]["group_id"] = " "
    with pytest.raises(ValueError):
        audit_labels(packet, assignments=items)


def _human_response(tmp_path):
    packet = _packet(tmp_path)
    manifest = packet / "manifest.json"
    document = json.loads(manifest.read_bytes())
    document["review_protocol"] = "human_visual_v1"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    response = {"version": 1, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "review_method": "human_visual", "human_attestation": True,
                "decisions": [{"item_id": item["item_id"], "source_sha256": item["source_sha256"],
                               "status": "pending", "label": None, "note": ""} for item in document["items"]]}
    path = tmp_path / "human-review-progress.json"
    return packet, response, path


def test_human_review_import_preserves_pending_uncertainty_corrections_and_receipts(tmp_path):
    packet, response, path = _human_response(tmp_path)
    response["decisions"][0].update(status="person", label="P001")
    response["decisions"][1].update(status="uncertain", note="Insufficient detail")
    path.write_text(json.dumps(response), encoding="utf-8")
    result = import_review(packet, path)
    assert result["labeled_items"] == 1 and result["unknown_items"] == 1
    assert result["pending_items"] == ["item-2", "item-3"]
    assert result["complete_single_label_groups"] == 0
    assert result["label_evidence"]["human_review_attested"] is True
    assert result["label_evidence"]["origin"] == "human_visual_attested"
    assert import_review(packet, path) == result
    assert len(list((packet / "responses").iterdir())) == 1
    response["decisions"][1].update(status="person", label="P002")
    response["decisions"][2].update(status="person", label="P001")
    path.write_text(json.dumps(response), encoding="utf-8")
    corrected = import_review(packet, path)
    assert len(corrected["mixed_groups"]) == 1
    assert len(corrected["labels_in_multiple_groups"]) == 1
    assert len(list((packet / "responses").iterdir())) == 2
    with pytest.raises(ValueError, match="viewer and import"):
        record_labels(packet)
    labels = packet / "labels.jsonl"
    labels.write_bytes(labels.read_bytes().replace(b"P002", b"P003"))
    with pytest.raises(ValueError, match="evidence does not match"):
        audit_labels(packet)


@pytest.mark.parametrize("change", ["attestation", "method", "manifest", "missing", "repeated", "pixels", "named", "status", "extra_field"])
def test_human_review_import_rejects_unbound_or_invented_review_data(tmp_path, change):
    packet, response, path = _human_response(tmp_path)
    if change == "attestation":
        response["human_attestation"] = False
    elif change == "method":
        response["review_method"] = "embedding_similarity"
    elif change == "manifest":
        response["manifest_sha256"] = "f" * 64
    elif change == "missing":
        response["decisions"].pop()
    elif change == "repeated":
        response["decisions"].append(response["decisions"][0])
    elif change == "pixels":
        response["decisions"][0]["source_sha256"] = "f" * 64
    elif change == "named":
        response["decisions"][0].update(status="person", label="Someone's name")
    elif change == "status":
        response["decisions"][0]["status"] = "model_match"
    else:
        response["decisions"][0]["model_score"] = .99
    path.write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises(ValueError):
        import_review(packet, path)
    assert not (packet / "labels.jsonl").exists()
    assert not (packet / "label-evidence.json").exists()
    assert not (packet / "responses").exists()
