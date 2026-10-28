from __future__ import annotations

import hashlib
import json

import pytest

from pipeline.recognition.label_audit import attach_review_context, audit_labels, import_review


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


def _supply_labels(packet, values):
    manifest = packet / "manifest.json"
    items = json.loads(manifest.read_bytes())["items"]
    rows = [{"item_id": item["item_id"], "source_sha256": item["source_sha256"],
             "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "label": label}
            for item, label in zip(items, values)]
    (packet / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_label_bindings_reject_changed_sources_manifest_and_progress(tmp_path):
    packet = _packet(tmp_path)
    _supply_labels(packet, ["A"])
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


def test_predictions_score_new_groups_without_relabeling_or_changing_packet(tmp_path):
    packet = _packet(tmp_path)
    _supply_labels(packet, ["A", "A", "B", "B"])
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


def _human_response(tmp_path, prefix=""):
    packet = _packet(tmp_path)
    manifest = packet / "manifest.json"
    document = json.loads(manifest.read_bytes())
    document["review_protocol"] = "human_visual_v1"
    for item in document["items"]:
        item["item_id"] = prefix + item["item_id"]
    manifest.write_text(json.dumps(document), encoding="utf-8")
    response = {"version": 1, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "review_method": "visual_only", "human_attestation": True,
                "decisions": [{"item_id": item["item_id"], "source_sha256": item["source_sha256"],
                               "status": "pending", "label": None, "note": ""} for item in document["items"]]}
    path = tmp_path / "human-review-progress.json"
    return packet, response, path


def test_combined_packets_find_cross_packet_joins_and_keep_each_provenance(tmp_path):
    packets = []
    predictions = []
    for index, codes in enumerate((("P001", "P001", "P002", "P002"), ("P003", "P003", None, "pending"))):
        folder = tmp_path / str(index)
        folder.mkdir()
        packet, response, path = _human_response(folder, prefix=f"{index}-")
        for row, label in zip(response["decisions"], codes, strict=True):
            row.update(status="pending" if label == "pending" else "uncertain" if label is None else "person",
                       label=label if label not in (None, "pending") else None)
        path.write_text(json.dumps(response))
        assert not import_review(packet, path)["mixed_groups"]
        packets.append(packet)
        for item in json.loads((packet / "manifest.json").read_bytes())["items"]:
            predictions.append({**item, "group_id": "cross-packet-join" if item["group_id"] == "group-a" else f"{index}-other"})
    before = [{str(p.relative_to(packet)): p.read_bytes() for p in packet.rglob("*") if p.is_file()} for packet in packets]
    report = audit_labels(packets, assignments=predictions)
    assert report["items"] == 8 and report["labeled_items"] == 6
    assert report["unknown_items"] == 1 and report["pending_items"] == ["1-item-3"]
    assert report["mixed_groups"] == [{"group_id": "cross-packet-join", "labels": ["P001", "P003"], "unresolved_items": 0}]
    assert report["labeled_crop_pairs"] == {"same_label_joined": 3, "same_label_separated": 0,
                                            "different_labels_joined": 4, "different_labels_separated": 8}
    assert report["manifest_sha256"] is None and report["labels_sha256"] is None
    assert len(report["source_packets"]) == 2
    assert report["label_evidence"]["human_review_attested"] is True
    assert report["label_evidence"]["independent_visual_review_attested"] is True
    assert all(p["label_evidence"]["origin"] == "human_review_attested" for p in report["source_packets"])
    assert audit_labels(packets[0]) == audit_labels([packets[0]])
    assert [{str(p.relative_to(packet)): p.read_bytes() for p in packet.rglob("*") if p.is_file()} for packet in packets] == before
    with pytest.raises(ValueError, match="combined grouping"):
        audit_labels(packets)
    with pytest.raises(ValueError, match="overlapping"):
        audit_labels([packets[0], packets[0]], assignments=predictions)
    with pytest.raises(ValueError, match="complete frozen source set"):
        audit_labels(packets, assignments=predictions[:-1])
    with pytest.raises(ValueError, match="At least one"):
        audit_labels([])
    response_path = next((packets[1] / "responses").iterdir())
    original_response = response_path.read_bytes()
    response_path.write_bytes(original_response + b"\n")
    with pytest.raises(ValueError, match="response changed"):
        audit_labels(packets, assignments=predictions)
    response_path.write_bytes(original_response)
    (packets[1] / "label-evidence.json").unlink()
    assert audit_labels(packets, assignments=predictions)["label_evidence"]["human_review_attested"] is False
    assert audit_labels(packets, assignments=predictions)["label_evidence"]["independent_visual_review_attested"] is False


def test_human_review_import_preserves_pending_uncertainty_corrections_and_receipts(tmp_path):
    packet, response, path = _human_response(tmp_path)
    response["decisions"][0].update(status="person", label="P001", quality="usable")
    response["decisions"][1].update(status="uncertain", quality="reject", note="Insufficient detail")
    path.write_text(json.dumps(response), encoding="utf-8")
    result = import_review(packet, path)
    assert result["labeled_items"] == 1 and result["unknown_items"] == 1
    assert result["pending_items"] == ["item-2", "item-3"]
    assert result["complete_single_label_groups"] == 0
    assert result["label_evidence"]["human_review_attested"] is True
    assert result["label_evidence"]["origin"] == "human_review_attested"
    assert result["crop_quality_reviews"] == {"usable": 1, "reject": 1, "unreviewed": 2}
    quality = packet / "quality-reviews.jsonl"
    assert [json.loads(line)["verdict"] for line in quality.read_text().splitlines()] == ["usable", "reject"]
    saved_quality = quality.read_bytes()
    quality.write_bytes(b"changed")
    with pytest.raises(ValueError, match="quality evidence changed"):
        audit_labels(packet)
    quality.write_bytes(saved_quality)
    assert import_review(packet, path) == result
    assert len(list((packet / "responses").iterdir())) == 1
    response["decisions"][1].update(status="person", label="P002")
    response["decisions"][2].update(status="person", label="P001")
    path.write_text(json.dumps(response), encoding="utf-8")
    corrected = import_review(packet, path)
    assert len(corrected["mixed_groups"]) == 1
    assert len(corrected["labels_in_multiple_groups"]) == 1
    assert len(list((packet / "responses").iterdir())) == 2
    labels = packet / "labels.jsonl"
    labels.write_bytes(labels.read_bytes().replace(b"P002", b"P003"))
    with pytest.raises(ValueError, match="evidence does not match"):
        audit_labels(packet)


@pytest.mark.parametrize("change", ["attestation", "method", "manifest", "missing", "repeated", "pixels", "named", "status", "quality", "extra_field"])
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
    elif change == "quality":
        response["decisions"][0]["quality"] = "automatic_quality_score"
    else:
        response["decisions"][0]["model_score"] = .99
    path.write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises(ValueError):
        import_review(packet, path)
    assert not (packet / "labels.jsonl").exists()
    assert not (packet / "label-evidence.json").exists()
    assert not (packet / "responses").exists()


@pytest.mark.parametrize("method", ["visual_only", "model_assisted", "human_visual"])
def test_review_attestation_separates_independence_from_human_authorship(tmp_path, method):
    packet, response, path = _human_response(tmp_path)
    response["review_method"] = method
    response["decisions"][0].update(status="person", label="P001", quality="usable")
    path.write_text(json.dumps(response), encoding="utf-8")
    report = import_review(packet, path)
    assert report["label_evidence"]["human_review_attested"] is True
    assert report["label_evidence"]["independent_visual_review_attested"] is (method == "visual_only")
    # Changing metadata alone cannot upgrade a previously assisted or legacy response.
    evidence_path = packet / "label-evidence.json"
    evidence = json.loads(evidence_path.read_bytes())
    evidence["review_method"] = "model_assisted" if method == "visual_only" else "visual_only"
    evidence["independent_visual_review_attested"] = True
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    assert audit_labels(packet)["label_evidence"]["independent_visual_review_attested"] is False
    saved = packet / "responses" / (evidence["response_sha256"] + ".json")
    saved.write_bytes(saved.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="response changed"):
        audit_labels(packet)


def _context_packet(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    import cv2
    import numpy as np

    packet, answers, _ = _human_response(tmp_path)
    (packet / "answers.json").write_text(json.dumps(answers))
    items = json.loads((packet / "manifest.json").read_bytes())["items"]
    display = [{**item, "code": f"S{n:04d}", "image": f"images/S{n:04d}.png"}
               for n, item in enumerate(items, 1)]
    (packet / "review-index.json").write_text(json.dumps({"manifest_sha256": answers["manifest_sha256"],
                                                         "groups": [{"code": "G001", "items": display}]}))
    session = tmp_path / "recordings" / "session"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(json.dumps({"timing": {"index_file": "timing.jsonl",
                                                         "anchor": {"monotonic_ns": "20000000000"}}}))
    (session / "samples.jsonl").write_text("{}\n")
    (session / "timing.jsonl").write_text(json.dumps({"sample_index": 0, "video_index": 0,
        "pair_source_offset_ms": 0, "cameras": {"A": {"frame_key": "run:A:100", "source_offset_ms": 0}}}))
    (session / "camera_a.mp4").write_bytes(b"source-video")
    context = packet / "context"
    context.mkdir()
    (context / "source-clock.json").write_text("[]")
    (context / "review.mp4").write_bytes(b"prepared-video")
    (context / "package.json").write_text(json.dumps({"source_session": str(session),
        "timing": {"source_clock": "source-clock.json"},
        "sources": {"inside": {"path": str(session / "camera_a.mp4"),
                              "sha256": hashlib.sha256(b"source-video").hexdigest()}}}))
    nominations = [{"capture_id": item["item_id"], "source_sha256": item["source_sha256"],
                    "session_id": "session", "recording_sample_index": 0, "camera_slot": "A",
                    "crop_code": shown["code"], "package": str(context / "package.json"),
                    "recorded_frame_key": "run:A:100", "exact_engine_frame": n == 0,
                    "source_clock_delta_ms": 0 if n == 0 else 33,
                    "video": str(context / "review.mp4"), "review_player_seconds": 0}
                   for n, (item, shown) in enumerate(zip(items[:2], display[:2], strict=True))]
    (packet / "context-index.json").write_text(json.dumps({"sources": nominations}))
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"prior-reviewed-source")
    (packet / "person-reference-index.json").write_text(json.dumps({"people": {"P052": [{
        "image": str(reference), "source_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "source_packet": "previous", "crop_code": "S0001"}]}}))
    source = tmp_path / "captures.sqlite3"
    with sqlite3.connect(source) as database:
        database.execute("CREATE TABLE captures(capture_id,face_sha256,run_id,slot_id,track_id,frame_index,timestamp_ms,track_bbox_json)")
        database.executemany("INSERT INTO captures VALUES (?,?,?,?,?,?,?,?)",
            [(item["item_id"], item["source_sha256"], "run", "A", 10 if n == 0 else 11,
              100 if n == 0 else 99, 20000 if n == 0 else 19967, "[0,0,40,40]")
             for n, item in enumerate(items)])
    ok, jpeg = cv2.imencode(".jpg", np.zeros((50, 80, 3), dtype=np.uint8))
    assert ok

    class Reader:
        def __init__(self, *, root):
            assert root == session.parent

        def frame(self, session_id, slot, *, at_seconds):
            assert (session_id, slot, at_seconds) == ("session", "A", 0)
            return SimpleNamespace(sample_index=0, jpeg=jpeg.tobytes(), width=80, height=50)

        def _sample_tracks(self, *_):
            # The second source has no matching recorded body. Never use its
            # old capture box to invent a person view at this nearby exposure.
            return [{"track_id": 10, "frame_index": 100, "bbox": [10, 5, 60, 45]}], (80, 50)

        def close(self):
            pass

    monkeypatch.setattr("pipeline.recording.library.RecordingLibrary", Reader)
    return source, packet


def test_recorded_video_does_not_replace_a_saved_capture_scene(tmp_path, monkeypatch):
    from pipeline.recognition.label_audit import _review_context
    source, packet = _context_packet(tmp_path, monkeypatch)
    attach_review_context(source, packet)
    manifest = json.loads((packet / 'manifest.json').read_bytes())
    context = json.loads((packet / 'review-context.json').read_bytes())
    saved = {**context['items']['item-1'], 'origin': 'capture', 'exact_exposure': True,
             'source_clock_delta_ms': 0, 'recorded_frame_key': 'run:A:99'}
    # Keep the exact capture's pixel binding when a later video attachment
    # nominates a different source exposure.
    manifest['capture_context'] = {'item-1': saved}
    (packet / 'manifest.json').write_text(json.dumps(manifest))
    digest = hashlib.sha256((packet / 'manifest.json').read_bytes()).hexdigest()
    context['manifest_sha256'] = digest
    context['items']['item-1'] = saved
    (packet / 'review-context.json').write_text(json.dumps(context))
    viewer = json.loads((packet / 'review-index.json').read_bytes())
    viewer['manifest_sha256'] = digest
    (packet / 'review-index.json').write_text(json.dumps(viewer))
    attach_review_context(source, packet)
    result, _ = _review_context(packet, digest)
    actual = result['items']['item-1']
    assert all(actual[key] == value for key, value in saved.items())
    assert actual['video_recorded_frame_key'] == 'run:A:100'
    assert actual['video_source_clock_delta_ms'] == 33
    assert actual['exact_exposure'] is True
    result['items']['item-1']['recorded_frame_key'] = 'run:A:100'
    (packet / 'review-context.json').write_text(json.dumps(result))
    with pytest.raises(ValueError, match='Saved capture context changed'):
        _review_context(packet, digest)


def test_recorded_context_keeps_native_sources_and_decisions_and_binds_review(tmp_path, monkeypatch):
    source, packet = _context_packet(tmp_path, monkeypatch)
    before = {name: (packet / name).read_bytes() for name in ("manifest.json", "context-index.json")}
    decisions = json.loads((packet / "answers.json").read_bytes())["decisions"]
    result = attach_review_context(source, packet)
    assert (result["context_images"], result["person_views"]) == (2, 1)
    contexts = json.loads((packet / "review-context.json").read_bytes())
    viewer = json.loads((packet / "review-index.json").read_bytes())
    assert viewer["references"]["P052"] == [{"code": "previous/S0001", "image": "../reference.png"}]
    assert contexts["items"]["item-0"]["exact_exposure"] is True
    assert contexts["items"]["item-1"]["exact_exposure"] is False
    assert "person" not in contexts["items"]["item-1"]
    answers = json.loads((packet / "answers.json").read_bytes())
    assert answers["decisions"] == decisions
    assert answers["human_attestation"] is False
    assert {name: (packet / name).read_bytes() for name in before} == before
    assert attach_review_context(source, packet) == result
    answers["human_attestation"] = True
    answers["decisions"][0].update(status="person", label="P001")
    response = tmp_path / "response.json"
    response.write_text(json.dumps({k: v for k, v in answers.items() if k != "context_sha256"}))
    with pytest.raises(ValueError, match="bind the current recorded context"):
        import_review(packet, response)
    response.write_text(json.dumps(answers))
    report = import_review(packet, response)
    assert report["labeled_items"] == 1
    assert report["label_evidence"]["context_sha256"] == result["context_sha256"]
    (packet / contexts["items"]["item-1"]["scene"]).write_bytes(b"changed scene")
    with pytest.raises(ValueError, match="context pixels"):
        audit_labels(packet)


@pytest.mark.parametrize("change", ["crop", "frame", "distance", "exposure", "video", "reference"])
def test_context_rejects_wrong_source_associations(tmp_path, monkeypatch, change):
    source, packet = _context_packet(tmp_path, monkeypatch)
    path = packet / "context-index.json"
    document = json.loads(path.read_bytes())
    row = document["sources"][0]
    if change == "crop":
        row["source_sha256"] = "f" * 64
    elif change == "frame":
        row["recorded_frame_key"] = "other-run:A:100"
    elif change == "distance":
        row["source_clock_delta_ms"] = 900
    elif change == "exposure":
        row["exact_engine_frame"] = False
    elif change == "video":
        (tmp_path / "recordings/session/camera_a.mp4").write_bytes(b"changed")
    else:
        (tmp_path / "reference.png").write_bytes(b"changed")
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        attach_review_context(source, packet)
    assert not (packet / "review-context.json").exists()
