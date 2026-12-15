"""Prepare human review packets and audit source-bound supplied labels.

Preparation copies exact PNGs into an offline viewer. Identity decisions must
come from a human; no recognition or automatic identity labeling is provided.
Use one writer per packet. Raw labels are private, durable evaluation data.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any

if __package__ in (None, ""):
    # Keep path-style CLI invocations working without an installed package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.runtime.tensorrt_manifest import file_sha256 as _sha256


def _atomic_write(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _review_context(packet: Path, manifest_hash: str) -> tuple[dict[str, Any], str | None]:
    path = packet / "review-context.json"
    if not path.exists():
        return {}, None
    document = json.loads(path.read_bytes())
    if document.get("manifest_sha256") != manifest_hash:
        raise ValueError("Review context belongs to a different crop packet")
    for identifier, saved in json.loads((packet / "manifest.json").read_bytes()).get("capture_context", {}).items():
        if any(document.get("items", {}).get(identifier, {}).get(key) != value for key, value in saved.items()):
            raise ValueError("Saved capture context changed")
    for name, digest in document["files"].items():
        source = (packet / name).resolve()
        if not source.is_relative_to(packet.resolve()) or _sha256(source) != digest:
            raise ValueError("Review context pixels or source bindings changed")
    for name, digest in document.get("reference_sources", {}).items():
        if _sha256(Path(name)) != digest:
            raise ValueError("Human reference pixels changed")
    return document, _sha256(path)


def _write_viewer(packet: Path, payload: dict[str, Any]) -> None:
    def image(path: str, caption: str, css: str = "") -> str:
        return (f'<figure class="{css}"><a href="{html.escape(path, quote=True)}">'
                f'<img src="{html.escape(path, quote=True)}" loading="lazy" alt="{html.escape(caption, quote=True)}">'
                f'</a><figcaption>{html.escape(caption)}</figcaption></figure>')

    sections = []
    for code, references in payload.get("references", {}).items():
        sections.append(f'<details><summary>{html.escape(code)} · reference images</summary><div class="crops">'
                        + "".join(image(item["image"], item["code"], "face") for item in references) + '</div></details>')
    for group in payload["groups"]:
        cards = []
        for item in group["items"]:
            pictures = image(item["image"], item["code"] + " · exact face", "face")
            context = item.get("context")
            details = '<p class="muted">Wider context unavailable.</p>'
            if context:
                match = "same exposure" if context["exact_exposure"] else f'nearby exposure · {abs(context["source_clock_delta_ms"]):.0f} ms apart'
                if context.get("person"):
                    pictures += image(context["person"], f"Person box · {match} · track hint", "person")
                marker = ""
                if context.get("box"):
                    x, y, width, height = [float(value) * 100 for value in context["box"]]
                    marker = f'<span class="box" style="left:{x}%;top:{y}%;width:{width}%;height:{height}%"></span>'
                scene_path = html.escape(context["scene"], quote=True)
                frame = context["recorded_frame_key"].rsplit(":", 1)[-1]
                caption = html.escape(f'Camera {context["camera_slot"]} · source F {frame} · {match}')
                video = ('<p><a href="' + html.escape(context["video"], quote=True)
                         + f'#t={float(context["video_seconds"]):.6f}">Video context</a></p>') if context.get("video") else ''
                details = (f'<div class="scene"><a href="{scene_path}"><img src="{scene_path}" loading="lazy" alt="{caption}"></a>{marker}</div>'
                           f'<p class="muted">{caption} · blue box is a track hint.</p>{video}')
            cards.append(f'<article><div class="portraits">{pictures}</div>{details}</article>')
        sections.append(f'<section><h2>{html.escape(group["code"])} · {len(group["items"])} crops</h2>'
                        f'<div class="crops">{"".join(cards)}</div></section>')
    template = Path(__file__).with_name("label_review.html").read_text(encoding="utf-8")
    viewer = template.replace("__REVIEW_BODY__", "\n".join(sections))
    _atomic_write(packet / "review-index.json", json.dumps(payload, indent=2) + "\n")
    _atomic_write(packet / "review.html", viewer)


def _packet(packet: Path) -> tuple[list[dict[str, str]], str]:
    manifest = packet / "manifest.json"
    raw = manifest.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or document.get("version") != 1 or not isinstance(document.get("items"), list):
        raise ValueError("Expected a version 1 metadata manifest with an items list")
    sources = document.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Manifest requires frozen source file hashes")
    for name, expected in sources.items():
        if not isinstance(name, str) or not isinstance(expected, str) or _sha256(packet / name) != expected:
            raise ValueError("A frozen source file changed")
    identifiers = set()
    for item in document["items"]:
        if not isinstance(item, dict) or set(item) != {"item_id", "group_id", "source_sha256"}:
            raise ValueError("Each item requires item_id, group_id and source_sha256 only")
        if any(not isinstance(value, str) or not value.strip() for value in item.values()):
            raise ValueError("Item metadata must contain nonempty strings")
        source_hash = item["source_sha256"]
        if len(source_hash) != 64 or any(character not in "0123456789abcdef" for character in source_hash):
            raise ValueError("Each item requires its exact SHA-256 source binding")
        if item["item_id"] in identifiers:
            raise ValueError("Repeated item_id in manifest")
        identifiers.add(item["item_id"])
    return document["items"], hashlib.sha256(raw).hexdigest()


def _labels(packet: Path, items: list[dict[str, str]], manifest_hash: str) -> dict[str, dict[str, Any]]:
    path = packet / "labels.jsonl"
    if not path.exists():
        return {}
    sources = {item["item_id"]: item["source_sha256"] for item in items}
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"item_id", "source_sha256", "manifest_sha256", "label"}:
            raise ValueError("Invalid supplied-label row")
        identifier = row["item_id"]
        if not isinstance(identifier, str) or identifier not in sources or identifier in labels:
            raise ValueError("Unknown or repeated labeled item_id")
        if row["manifest_sha256"] != manifest_hash or row["source_sha256"] != sources[identifier]:
            raise ValueError("Label bindings do not match the frozen packet")
        if row["label"] is not None and (not isinstance(row["label"], str) or not row["label"].strip()):
            raise ValueError("A label must be a nonempty string or null for unknown")
        labels[identifier] = row
    return labels


def _review_inputs(packet: Path) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]], dict[str, Any]]:
    items, manifest_hash = _packet(packet)
    labels = _labels(packet, items, manifest_hash)
    label_path = packet / "labels.jsonl"
    label_hash = _sha256(label_path) if label_path.exists() else None
    evidence = {"origin": "unverified", "human_review_attested": False}
    independent = False
    provenance = packet / "label-evidence.json"
    if provenance.exists():
        evidence = json.loads(provenance.read_bytes())
        if (not isinstance(evidence, dict) or evidence.get("manifest_sha256") != manifest_hash
                or evidence.get("labels_sha256") != label_hash):
            raise ValueError("Label evidence does not match the current labels or manifest")
        if evidence.get("origin") in ("human_visual_attested", "human_review_attested"):
            digest = evidence.get("response_sha256")
            if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                    or evidence.get("human_review_attested") is not True):
                raise ValueError("Invalid human-review provenance")
            response_path = packet / "responses" / (digest + ".json")
            if _sha256(response_path) != digest:
                raise ValueError("Human review response changed")
            response = json.loads(response_path.read_bytes())
            independent = (evidence.get("review_method") == "visual_only"
                           and response.get("review_method") == "visual_only")
            if evidence.get("context_sha256") is not None:
                if _review_context(packet, manifest_hash)[1] != evidence["context_sha256"]:
                    raise ValueError("Human review context changed")
            if evidence.get("quality_reviews_sha256") is not None:
                if _sha256(packet / "quality-reviews.jsonl") != evidence["quality_reviews_sha256"]:
                    raise ValueError("Human crop quality evidence changed")
    evidence["independent_visual_review_attested"] = independent
    return items, labels, {"path": str(packet.resolve()), "manifest_sha256": manifest_hash,
                           "labels_sha256": label_hash if labels else None, "label_evidence": evidence}


def audit_labels(packet: Path | list[Path], *, assignments: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Score frozen groups or new predictions for the exact same source set.

    Supplied predictions use manifest item metadata, never replacement labels.
    Crop labels do not supply visit boundaries or prove reviewer independence.
    Multiple packets need disjoint sources, shared person codes and complete
    predictions for the combined gallery; their earlier groups are not one snapshot.
    """
    packets = [packet] if isinstance(packet, Path) else packet
    if not packets:
        raise ValueError("At least one label packet is required")
    if len(packets) > 1 and assignments is None:
        raise ValueError("Multiple label packets require combined grouping predictions")
    items, labels, sources = [], {}, []
    identifiers: set[str] = set()
    for source in packets:
        source_items, source_labels, metadata = _review_inputs(source)
        if any(item["item_id"] in identifiers for item in source_items):
            raise ValueError("Label packets contain overlapping source items")
        identifiers.update(item["item_id"] for item in source_items)
        items.extend(source_items)
        labels.update(source_labels)
        sources.append(metadata)
    if assignments is not None:
        expected_sources = {item["item_id"]: item["source_sha256"] for item in items}
        predicted = {}
        for item in assignments:
            if not isinstance(item, dict) or set(item) != {"item_id", "group_id", "source_sha256"}:
                raise ValueError("Each prediction requires item_id, group_id and source_sha256 only")
            if any(not isinstance(value, str) or not value.strip() for value in item.values()):
                raise ValueError("Prediction metadata must contain nonempty strings")
            identifier = item["item_id"]
            if identifier in predicted or expected_sources.get(identifier) != item["source_sha256"]:
                raise ValueError("Predictions repeat an item or differ from frozen source images")
            predicted[identifier] = item
        if predicted.keys() != expected_sources.keys():
            raise ValueError("Predictions must include the complete frozen source set")
        items = [predicted[item["item_id"]] for item in items]
    groups: dict[str, list[str]] = defaultdict(list)
    groups_per_label: dict[str, set[str]] = defaultdict(set)
    for item in items:
        identifier, group = item["item_id"], item["group_id"]
        groups[group].append(identifier)
        label = labels.get(identifier, {}).get("label")
        if label is not None:
            groups_per_label[label].add(group)
    mixed = []
    complete = 0
    same_joined = 0
    all_joined = 0
    for group, identifiers in sorted(groups.items()):
        supplied = [labels.get(identifier, {}).get("label") for identifier in identifiers]
        known = {label for label in supplied if label is not None}
        unresolved = sum(label is None for label in supplied)
        counts = Counter(label for label in supplied if label is not None)
        same_joined += sum(count * (count - 1) // 2 for count in counts.values())
        resolved = len(supplied) - unresolved
        all_joined += resolved * (resolved - 1) // 2
        if len(known) > 1:
            mixed.append({"group_id": group, "labels": sorted(known), "unresolved_items": unresolved})
        complete += len(known) == 1 and unresolved == 0
    unknown = sum(row["label"] is None for row in labels.values())
    label_counts = Counter(row["label"] for row in labels.values() if row["label"] is not None)
    same_pairs = sum(count * (count - 1) // 2 for count in label_counts.values())
    resolved = len(labels) - unknown
    different_pairs = resolved * (resolved - 1) // 2 - same_pairs
    wrong_joined = all_joined - same_joined
    evidence = sources[0]["label_evidence"] if len(sources) == 1 else {
        "origin": "combined_source_packets",
        "human_review_attested": all(source["label_evidence"].get("human_review_attested") is True for source in sources),
        "independent_visual_review_attested": all(source["label_evidence"]["independent_visual_review_attested"] for source in sources),
        "scope": "Attestation status summarizes the original packets; no new human attestation is created. "
                 "The caller must supply consistent person codes across packets.",
    }
    result = {
        "manifest_sha256": sources[0]["manifest_sha256"] if len(sources) == 1 else None,
        "assignment_basis": "current_predictions" if assignments is not None else "frozen_packet",
        "assignments_sha256": hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "labels_sha256": sources[0]["labels_sha256"] if len(sources) == 1 else None,
        "label_evidence": evidence,
        "review_status": "complete" if len(labels) - unknown == len(items) else "partial" if labels else "unreviewed",
        "items": len(items), "groups": len(groups),
        "labeled_items": len(labels) - unknown, "unknown_items": unknown,
        "pending_items": [item["item_id"] for item in items if item["item_id"] not in labels],
        "complete_single_label_groups": complete,
        "mixed_groups": mixed,
        "labeled_crop_pairs": {
            "same_label_joined": same_joined,
            "same_label_separated": same_pairs - same_joined,
            "different_labels_joined": wrong_joined,
            "different_labels_separated": different_pairs - wrong_joined,
        },
        "crop_pair_join_precision": same_joined / all_joined if all_joined else None,
        "same_label_crop_pair_recall": same_joined / same_pairs if same_pairs else None,
        "labels_in_multiple_groups": [
            {"label": label, "group_ids": sorted(identifiers)}
            for label, identifiers in sorted(groups_per_label.items()) if len(identifiers) > 1
        ],
        "scope": "Consistency of supplied labels against source-bound assignments only. "
                 "Unknown and pending items cannot establish group purity. "
                 "Labels are not inferred or independently verified by this tool. "
                 "Crop pairs are correlated, exclude unresolved items and are not independent trials. "
                 "Crop labels do not supply visit boundaries. "
                 "This is not an identity-recognition or population-accuracy result.",
    }
    if len(sources) > 1:
        result["source_packets"] = sources
    quality = Counter()
    for source in sources:
        if source["label_evidence"].get("quality_reviews_sha256"):
            quality.update(json.loads(line)["verdict"] for line in
                           (Path(source["path"]) / "quality-reviews.jsonl").read_text(encoding="utf-8").splitlines())
    result["crop_quality_reviews"] = {**dict(quality), "unreviewed": len(items) - sum(quality.values())}
    return result


def prepare_review(source: Path, packet: Path) -> dict[str, Any]:
    """Freeze exact pixels in chronological source batches without model grouping."""
    from contextlib import closing
    import cv2
    import numpy as np

    if packet.exists():
        raise ValueError("Review output already exists; resume it instead of overwriting")
    if not packet.parent.is_dir():
        raise ValueError("Review output parent must exist")
    source = source.resolve()
    with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True, timeout=2.0)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        rows = database.execute(
            "SELECT capture_id,encounter_id,face_sha256,slot_id,frame_index,timestamp_ms,"
            "face_bbox_json,track_bbox_json,run_id,track_id FROM captures ORDER BY rowid"
        ).fetchall()
        pixels = {row[0]: bytes(row[1]) for row in database.execute("SELECT capture_id,face_png FROM captures")}
        scenes = {}
        if database.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='capture_scenes'").fetchone():
            scenes = {(row['run_id'], row['slot_id'], row['frame_index']): row
                      for row in database.execute("SELECT * FROM capture_scenes")}
    if not rows:
        raise ValueError("No retained crops to review")
    # A source batch is a navigation unit, never a predicted permanent person.
    grouped: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        grouped[str(row["encounter_id"])].append(row)
    order = list(grouped)
    with tempfile.TemporaryDirectory(prefix=".human-review-", dir=packet.parent) as temporary:
        staging = Path(temporary) / "packet"
        (staging / "images").mkdir(parents=True)
        items, display, sources, contexts, decoded = [], [], {}, {}, {}
        for group_number, group in enumerate(order, 1):
            card = {"code": f"B{group_number:03d}", "items": []}
            for row in grouped[group]:
                identifier, digest = str(row["capture_id"]), str(row["face_sha256"])
                png = pixels[identifier]
                if hashlib.sha256(png).hexdigest() != digest or not png.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Saved crop pixels do not match their PNG source hash")
                code = f"S{len(items) + 1:04d}"
                relative = f"images/{code}.png"
                (staging / relative).write_bytes(png)
                sources[relative] = digest
                scene_key = (row['run_id'], row['slot_id'], row['frame_index'])
                if scene_key in scenes:
                    saved = scenes[scene_key]
                    if hashlib.sha256(saved['jpeg']).hexdigest() != saved['sha256']:
                        raise ValueError("Saved capture scene hash changed")
                    scene = f"context-images/{saved['sha256']}.jpg"
                    if scene not in sources:
                        (staging / 'context-images').mkdir(exist_ok=True)
                        (staging / scene).write_bytes(saved['jpeg'])
                        sources[scene] = saved['sha256']
                        decoded[scene] = cv2.imdecode(np.frombuffer(saved['jpeg'], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if decoded[scene] is None:
                        raise ValueError("Saved capture scene is not a JPEG image")
                    context = {"origin": "capture", "source_sha256": digest, "scene": scene,
                               "camera_slot": row['slot_id'], "exact_exposure": True,
                               "source_clock_delta_ms": 0, "track_id": row['track_id'],
                               "recorded_frame_key": f"{row['run_id']}:{row['slot_id']}:{row['frame_index']}"}
                    box = json.loads(row['track_bbox_json'])
                    size = [saved['source_width'], saved['source_height']]
                    x1, y1, x2, y2 = [min(1., max(0., value / size[i % 2])) for i, value in enumerate(box)]
                    if x2 > x1 and y2 > y1:
                        context['box'] = [x1, y1, x2 - x1, y2 - y1]
                        person = f"context-images/{code}-person.png"
                        _write_person_view(decoded[scene], context['box'], staging / person)
                        context['person'] = person
                        sources[person] = _sha256(staging / person)
                    contexts[identifier] = context
                items.append({"item_id": identifier, "group_id": group, "source_sha256": digest})
                card["items"].append({"item_id": identifier, "source_sha256": digest, "code": code, "image": relative,
                                      "encounter_id": group, "camera_slot": str(row["slot_id"]),
                                      "source_frame_index": int(row["frame_index"]),
                                      "source_timestamp_ms": float(row["timestamp_ms"]),
                                      "face_box": json.loads(row["face_bbox_json"]),
                                      "person_box": json.loads(row["track_bbox_json"])})
                if identifier in contexts:
                    card['items'][-1]['context'] = contexts[identifier]
            display.append(card)
        document = {
            "version": 1, "review_protocol": "human_visual_v1", "sources": sources, "items": items,
            "grouping_basis": "source_encounters",
            "capture_context": contexts,
            "scope": "Visual review of all retained crops. Source batches are not identity labels or model predictions. "
                     "Human identity decisions only; no names, model suggestions, visit labels or holdout claim.",
        }
        manifest = staging / "manifest.json"
        manifest.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_hash = _sha256(manifest)
        payload = {"manifest_sha256": manifest_hash, "groups": display}
        answers = {
            "version": 1, "manifest_sha256": manifest_hash, "review_method": "visual_only",
            "human_attestation": False,
            "decisions": [{"item_id": item["item_id"], "source_sha256": item["source_sha256"],
                           "status": "pending", "label": None, "quality": None, "note": ""} for item in items],
        }
        if contexts:
            _atomic_write(staging / 'review-context.json', json.dumps({
                'manifest_sha256': manifest_hash, 'items': contexts,
                'files': {name: digest for name, digest in sources.items() if name.startswith('context-images/')},
                'recording_sources': {}, 'reference_sources': {},
                'scope': 'Same-exposure saved capture overviews. Person boxes nominate a body; they do not establish face ownership.',
            }, indent=2, sort_keys=True) + '\n')
            answers['context_sha256'] = payload['context_sha256'] = _sha256(staging / 'review-context.json')
        (staging / "answers.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
        _write_viewer(staging, payload)
        staging.rename(packet)
    return {"packet": str(packet.resolve()), "groups": len(display), "batches": len(display),
            "crops": len(items), "context_images": len(contexts), "manifest_sha256": manifest_hash}


def _write_person_view(pixels: Any, box: list[float], output: Path) -> None:
    import cv2

    height, width = pixels.shape[:2]
    x, y, w, h = box
    left, right = max(0, math.floor((x - .05) * width)), min(width, math.ceil((x + w + .05) * width))
    top, bottom = max(0, math.floor((y - .05) * height)), min(height, math.ceil((y + h + .05) * height))
    if not cv2.imwrite(str(output), pixels[top:bottom, left:right]):
        raise RuntimeError("Could not save person view")


def attach_review_context(source: Path, packet: Path) -> dict[str, Any]:
    """Add recorded person/scene views without changing frozen crops or decisions.

    context-index.json supplies source-clock nominations from preserved review
    packages. A recorded track box is a navigation hint, never an identity label.
    """
    from contextlib import ExitStack, closing
    import cv2
    import numpy as np
    from pipeline.recording.library import RecordingLibrary
    from pipeline.recording.timing import TimingIndex

    packet = packet.resolve()
    items, manifest_hash = _packet(packet)
    existing, _ = _review_context(packet, manifest_hash)
    expected = {item["item_id"]: item["source_sha256"] for item in items}
    index_path = packet / "context-index.json"
    nominations = json.loads(index_path.read_bytes())["sources"]
    seen = set()
    for row in nominations:
        identifier = row["capture_id"]
        if identifier in seen or expected.get(identifier) != row["source_sha256"]:
            raise ValueError("Context nomination repeats or changes a frozen crop")
        seen.add(identifier)
    with closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as database:
        database.row_factory = sqlite3.Row
        columns = "capture_id,face_sha256,run_id,slot_id,track_id,frame_index,timestamp_ms"
        captures = {row["capture_id"]: dict(row) for row in database.execute(f"SELECT {columns} FROM captures")
                    if row["capture_id"] in expected}
    if any(captures.get(key, {}).get("face_sha256") != digest for key, digest in expected.items()):
        raise ValueError("Context database differs from the frozen crop sources")

    files = {**existing.get('files', {}), "context-index.json": _sha256(index_path)}
    contexts, raw_sources = dict(existing.get('items', {})), dict(existing.get('recording_sources', {}))
    sessions = {}
    output = packet / "context-images"
    output.mkdir(exist_ok=True)

    def bind(path: Path) -> str:
        relative = path.resolve().relative_to(packet).as_posix()
        if relative not in files:
            files[relative] = _sha256(path)
        return relative

    # One existing reader owns source-time selection, decoding and JPEG output.
    libraries = {}
    with ExitStack() as readers:
        for row in sorted(nominations, key=lambda row: (row["session_id"], row["recording_sample_index"], row["camera_slot"])):
            capture = captures[row["capture_id"]]
            package_path = Path(row["package"])
            if package_path not in sessions:
                package = json.loads(package_path.read_bytes())
                session = Path(package["source_session"])
                manifest = json.loads((session / "manifest.json").read_bytes())
                timing = TimingIndex.load(session, manifest)
                sessions[package_path] = package, session, manifest, timing
                bind(package_path)
                bind(package_path.parent / package["timing"]["source_clock"])
                for path in (session / "manifest.json", session / manifest["timing"]["index_file"],
                             session / manifest.get("samples_file", "samples.jsonl")):
                    raw_sources[str(path)] = _sha256(path)
                for video in package["sources"].values():
                    path = Path(video["path"])
                    digest = _sha256(path)
                    if digest != video["sha256"]:
                        raise ValueError("Recorded source video changed")
                    raw_sources[str(path)] = digest
            package, session, manifest, timing = sessions[package_path]
            if session.parent not in libraries:
                libraries[session.parent] = readers.enter_context(closing(RecordingLibrary(root=session.parent)))
            library = libraries[session.parent]
            slot, index = row["camera_slot"], row["recording_sample_index"]
            observation = next((value for value in timing.rows if value.get("sample_index") == index), None)
            recorded_key = (observation or {}).get("cameras", {}).get(slot, {}).get("frame_key")
            prefix = f"{capture['run_id']}:{capture['slot_id']}:"
            if (slot != capture["slot_id"] or not isinstance(recorded_key, str)
                    or not recorded_key.startswith(prefix) or recorded_key != row["recorded_frame_key"]):
                raise ValueError("Context frame key does not match the captured camera/run")
            exact = recorded_key == prefix + str(capture["frame_index"])
            delta_ms = float(row["source_clock_delta_ms"])
            actual_delta = (int(manifest["timing"]["anchor"]["monotonic_ns"]) / 1_000_000
                            + observation["cameras"][slot]["source_offset_ms"] - capture["timestamp_ms"])
            if (exact != row["exact_engine_frame"] or not math.isfinite(delta_ms) or abs(actual_delta) > 500
                    or not math.isclose(abs(actual_delta), abs(delta_ms), abs_tol=1)):
                raise ValueError("Context exposure match or source-clock distance is invalid")
            frame = library.frame(session.name, slot, at_seconds=timing.sample_time_seconds(index))
            if frame.sample_index != index:
                raise ValueError("Recording reader selected a different source sample")
            scene = output / f"{session.name}-{slot}-{index:06d}.jpg"
            scene.write_bytes(frame.jpeg)
            context = {"source_sha256": row["source_sha256"], "scene": bind(scene),
                       "camera_slot": slot, "sample_index": index, "exact_exposure": exact,
                       "source_clock_delta_ms": delta_ms, "recorded_frame_key": recorded_key,
                       "video": bind(Path(row["video"])), "video_seconds": row["review_player_seconds"],
                       "track_id": capture["track_id"]}
            tracks, size = library._sample_tracks(session, manifest, slot, index)
            track = next((track for track in tracks if track.get("track_id") == capture["track_id"]
                          and track.get("frame_index") == int(recorded_key.rsplit(":", 1)[1])), None)
            # Only the recorded observation supplies the person box. Do not move
            # an old capture box onto a nearby exposure when its track is absent.
            box = track.get("bbox") if track else None
            if isinstance(box, (list, tuple)) and len(box) == 4 and all(math.isfinite(float(v)) for v in box):
                x1, y1, x2, y2 = [min(1.0, max(0.0, float(v) / size[i % 2])) for i, v in enumerate(box)]
                if x2 > x1 and y2 > y1:
                    context["box"] = [x1, y1, x2 - x1, y2 - y1]
                    pixels = cv2.imdecode(np.frombuffer(frame.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    person = output / f"{row['crop_code']}-recorded-person.png"
                    _write_person_view(pixels, context['box'], person)
                    context["person"] = bind(person)
            original = contexts.get(row['capture_id'], {})
            if original.get('origin') == 'capture':
                context = {**original, 'video': context['video'], 'video_seconds': context['video_seconds'],
                           'video_source_clock_delta_ms': delta_ms, 'video_recorded_frame_key': recorded_key}
            contexts[row["capture_id"]] = context
    references, reference_sources = {}, {}
    reference_index = packet / "person-reference-index.json"
    if reference_index.exists():
        bind(reference_index)
        for code, views in json.loads(reference_index.read_bytes())["people"].items():
            references[code] = []
            for view in views:
                path = Path(view["image"]).resolve()
                if _sha256(path) != view["source_sha256"]:
                    raise ValueError("Human reference pixels changed")
                reference_sources[str(path)] = view["source_sha256"]
                references[code].append({"code": f"{view['source_packet']}/{view['crop_code']}",
                                         "image": Path(os.path.relpath(path, packet)).as_posix()})
    document = {"manifest_sha256": manifest_hash, "files": files, "items": contexts,
                "recording_sources": raw_sources, "reference_sources": reference_sources,
                "scope": "Recorded context; nearby exposures and tracker boxes are hints, not identity proof."}
    _atomic_write(packet / "review-context.json", json.dumps(document, indent=2, sort_keys=True) + "\n")
    context_hash = _review_context(packet, manifest_hash)[1]
    payload = json.loads((packet / "review-index.json").read_bytes())
    payload["context_sha256"] = context_hash
    payload["references"] = references
    for group in payload["groups"]:
        for item in group["items"]:
            item.pop("context", None)
            if item["item_id"] in contexts:
                item["context"] = contexts[item["item_id"]]
    _write_viewer(packet, payload)
    answers = json.loads((packet / "answers.json").read_bytes())
    if answers.get("context_sha256") != context_hash:
        answers.update(context_sha256=context_hash, human_attestation=False)
        _atomic_write(packet / "answers.json", json.dumps(answers, indent=2) + "\n")
    return {"crops": len(items), "context_images": len(contexts),
            "person_views": sum("person" in value for value in contexts.values()), "context_sha256": context_hash}


def import_review(packet: Path, response_path: Path) -> dict[str, Any]:
    """Import a full progress snapshot; pending and uncertain remain distinct."""
    items, manifest_hash = _packet(packet)
    document = json.loads((packet / "manifest.json").read_bytes())
    if document.get("review_protocol") != "human_visual_v1":
        raise ValueError("Use a prepared human review packet")
    raw = response_path.read_bytes()
    response = json.loads(raw)
    if (not isinstance(response, dict) or type(response.get("version")) is not int or response.get("version") != 1
            or response.get("manifest_sha256") != manifest_hash
            or response.get("review_method") not in ("visual_only", "model_assisted", "human_visual")
            or response.get("human_attestation") is not True
            or not isinstance(response.get("decisions"), list)):
        raise ValueError("Expected a source-bound response with an explicit human-review attestation")
    context_hash = _review_context(packet, manifest_hash)[1]
    if response.get("context_sha256") != context_hash:
        raise ValueError("Human review response does not bind the current recorded context")
    sources = {item["item_id"]: item["source_sha256"] for item in items}
    decisions = {}
    for row in response["decisions"]:
        if not isinstance(row, dict) or not {"item_id", "source_sha256", "status", "label"} <= row.keys() or row.keys() - {"item_id", "source_sha256", "status", "label", "quality", "note"}:
            raise ValueError("Invalid human review decision fields")
        identifier = row["item_id"]
        if not isinstance(identifier, str) or identifier in decisions or sources.get(identifier) != row["source_sha256"]:
            raise ValueError("Human review repeats an item or changes frozen source bindings")
        if row["status"] not in ("pending", "person", "uncertain"):
            raise ValueError("Invalid human review status")
        if (row["status"] == "person" and (not isinstance(row["label"], str) or not re.fullmatch(r"P[0-9]{3,}", row["label"]))) or (row["status"] != "person" and row["label"] is not None):
            raise ValueError("Use anonymous P001-style person codes; other decisions require null labels")
        if "note" in row and (not isinstance(row["note"], str) or len(row["note"]) > 1000):
            raise ValueError("Review notes must be strings of at most 1000 characters")
        if row.get("quality") not in (None, "usable", "reject", "uncertain"):
            raise ValueError("Crop quality must be usable, reject, uncertain or null for unreviewed")
        decisions[identifier] = row
    if decisions.keys() != sources.keys():
        raise ValueError("Human review must contain the complete frozen set, with pending entries for unfinished crops")
    labels = "".join(json.dumps({"item_id": item["item_id"], "source_sha256": item["source_sha256"],
        "manifest_sha256": manifest_hash, "label": decisions[item["item_id"]]["label"]}, sort_keys=True) + "\n"
        for item in items if decisions[item["item_id"]]["status"] != "pending")
    digest = hashlib.sha256(raw).hexdigest()
    (packet / "responses").mkdir(exist_ok=True)
    saved = packet / "responses" / (digest + ".json")
    if saved.exists() and saved.read_bytes() != raw:
        raise ValueError("Saved response hash collision")
    if not saved.exists():
        saved.write_bytes(raw)
    _atomic_write(packet / "labels.jsonl", labels)
    quality = "".join(json.dumps({"capture_id": item["item_id"], "source_face_sha256": item["source_sha256"],
        "verdict": decisions[item["item_id"]]["quality"], "defects": [],
        "notes": decisions[item["item_id"]].get("note", "")}, sort_keys=True) + "\n"
        for item in items if decisions[item["item_id"]].get("quality") is not None)
    _atomic_write(packet / "quality-reviews.jsonl", quality)
    _atomic_write(packet / "label-evidence.json", json.dumps({
        "origin": "human_review_attested", "human_review_attested": True,
        "review_method": response["review_method"],
        "independent_visual_review_attested": response["review_method"] == "visual_only",
        "manifest_sha256": manifest_hash, "labels_sha256": _sha256(packet / "labels.jsonl"),
        "response_sha256": digest,
        "context_sha256": context_hash,
        "quality_reviews_sha256": _sha256(packet / "quality-reviews.jsonl"),
        "scope": "Human review is attested by the submitter, not verified by software. "
                 "Only visual_only attests judgments made without identity-model outputs or model-based quality rules. "
                 "Legacy human_visual leaves independence unspecified. Attestation does not establish an untouched holdout or population accuracy.",
    }, indent=2, sort_keys=True) + "\n")
    return audit_labels(packet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Freeze exact crops in chronological face/person/scene source batches")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("packet", type=Path)
    context = commands.add_parser("context", help="Attach person and full-scene views from a source-clock context index")
    context.add_argument("source", type=Path)
    context.add_argument("packet", type=Path)
    ingest = commands.add_parser("import", help="Validate and import a human review progress export")
    ingest.add_argument("packet", type=Path)
    ingest.add_argument("response", type=Path)
    report = commands.add_parser("report", help="Validate bindings and save a label-consistency report")
    report.add_argument("packet", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            print(json.dumps(prepare_review(args.source, args.packet), sort_keys=True))
            return
        if args.command == "context":
            print(json.dumps(attach_review_context(args.source, args.packet), sort_keys=True))
            return
        result = import_review(args.packet, args.response) if args.command == "import" else audit_labels(args.packet)
        output = args.packet / "report.json"
        _atomic_write(output, json.dumps(result, indent=2, sort_keys=True) + "\n")
    except (ValueError, OSError) as error:
        parser.exit(2, f"Label audit stopped: {error}\n")
    print(json.dumps({"report": str(output.resolve()), "review_status": result["review_status"], "items": result["items"],
                      "labeled_items": result["labeled_items"], "unknown_items": result["unknown_items"],
                      "pending_items": len(result["pending_items"]),
                      "label_origin": result["label_evidence"]["origin"],
                      "human_review_attested": result["label_evidence"]["human_review_attested"],
                      "mixed_groups_in_labeled_subset": len(result["mixed_groups"]) if result["labeled_items"] else None,
                      "labels_in_multiple_groups": len(result["labels_in_multiple_groups"]) if result["labeled_items"] else None}, sort_keys=True))


if __name__ == "__main__":
    main()
