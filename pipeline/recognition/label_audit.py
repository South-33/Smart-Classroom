"""Prepare human review packets and audit source-bound supplied labels.

Preparation copies exact PNGs into an offline viewer. Identity decisions must
come from a human; no recognition or automatic identity labeling is provided.
Use one writer per packet. Raw labels are private, durable evaluation data.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    provenance = packet / "label-evidence.json"
    if provenance.exists():
        evidence = json.loads(provenance.read_bytes())
        if (not isinstance(evidence, dict) or evidence.get("manifest_sha256") != manifest_hash
                or evidence.get("labels_sha256") != label_hash):
            raise ValueError("Label evidence does not match the current labels or manifest")
        if evidence.get("origin") == "human_visual_attested":
            digest = evidence.get("response_sha256")
            if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                    or evidence.get("human_review_attested") is not True):
                raise ValueError("Invalid human-review provenance")
            if _sha256(packet / "responses" / (digest + ".json")) != digest:
                raise ValueError("Human review response changed")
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
    return result


def prepare_review(source: Path, packet: Path) -> dict[str, Any]:
    """Freeze exact pixels and automatic groups, with no inferred person labels."""
    from contextlib import closing
    from pipeline.recognition.candidate_gallery import _capture_rows, replay_review_topology
    from pipeline.recognition.candidate_profiles import build_candidate_profiles

    if packet.exists():
        raise ValueError("Review output already exists; resume it instead of overwriting")
    if not packet.parent.is_dir():
        raise ValueError("Review output parent must exist")
    source = source.resolve()
    with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True, timeout=2.0)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        rows = _capture_rows(database)
        pixels = {row[0]: bytes(row[1]) for row in database.execute("SELECT capture_id,face_png FROM captures")}
    if not rows:
        raise ValueError("No retained crops to review")
    profiles = build_candidate_profiles(rows, replay_review_topology({row["encounter_id"] for row in rows}, []))
    group_of = {member: profile["profile_id"] for profile in profiles for member in profile["encounter_ids"]}
    # Stable blind codes hide raw IDs and avoid presenting inferred identities.
    grouped: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        grouped[group_of[row["encounter_id"]]].append(row)
    order = sorted(grouped, key=lambda group: hashlib.sha256(group.encode()).digest())
    with tempfile.TemporaryDirectory(prefix=".human-review-", dir=packet.parent) as temporary:
        staging = Path(temporary) / "packet"
        (staging / "images").mkdir(parents=True)
        items, display, sources = [], [], {}
        for group_number, group in enumerate(order, 1):
            card = {"code": f"G{group_number:03d}", "items": []}
            for row in grouped[group]:
                identifier, digest = str(row["capture_id"]), str(row["face_sha256"])
                png = pixels[identifier]
                if hashlib.sha256(png).hexdigest() != digest or not png.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Saved crop pixels do not match their PNG source hash")
                code = f"S{len(items) + 1:04d}"
                relative = f"images/{code}.png"
                (staging / relative).write_bytes(png)
                sources[relative] = digest
                items.append({"item_id": identifier, "group_id": group, "source_sha256": digest})
                card["items"].append({"item_id": identifier, "source_sha256": digest, "code": code, "image": relative})
            display.append(card)
        document = {
            "version": 1, "review_protocol": "human_visual_v1", "sources": sources, "items": items,
            "scope": "Development review of all retained crops. Automatic group boundaries are hypotheses. "
                     "Human identity decisions only; no names, model suggestions, visit labels or holdout claim.",
        }
        manifest = staging / "manifest.json"
        manifest.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_hash = _sha256(manifest)
        payload = {"manifest_sha256": manifest_hash, "groups": display}
        answers = {
            "version": 1, "manifest_sha256": manifest_hash, "review_method": "human_visual",
            "human_attestation": False,
            "decisions": [{"item_id": item["item_id"], "source_sha256": item["source_sha256"],
                           "status": "pending", "label": None, "note": ""} for item in items],
        }
        (staging / "answers.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
        template = Path(__file__).with_name("label_review.html").read_text(encoding="utf-8")
        viewer = template.replace("__REVIEW_DATA__", json.dumps(payload).replace("<", "\\u003c"))
        (staging / "review.html").write_text(viewer, encoding="utf-8")
        (staging / "review-index.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        staging.rename(packet)
    return {"packet": str(packet.resolve()), "groups": len(display), "crops": len(items), "manifest_sha256": manifest_hash}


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
            or response.get("review_method") != "human_visual"
            or response.get("human_attestation") is not True
            or not isinstance(response.get("decisions"), list)):
        raise ValueError("Expected a source-bound response with an explicit human-review attestation")
    sources = {item["item_id"]: item["source_sha256"] for item in items}
    decisions = {}
    for row in response["decisions"]:
        if not isinstance(row, dict) or not {"item_id", "source_sha256", "status", "label"} <= row.keys() or row.keys() - {"item_id", "source_sha256", "status", "label", "note"}:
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
    _atomic_write(packet / "label-evidence.json", json.dumps({
        "origin": "human_visual_attested", "human_review_attested": True,
        "manifest_sha256": manifest_hash, "labels_sha256": _sha256(packet / "labels.jsonl"),
        "response_sha256": digest,
        "scope": "Human review is attested by the submitter, not verified by software. "
                 "This is development evidence, not independent held-out production accuracy.",
    }, indent=2, sort_keys=True) + "\n")
    return audit_labels(packet)


def record_labels(packet: Path, item_id: str | None = None) -> None:
    items, manifest_hash = _packet(packet)
    if json.loads((packet / "manifest.json").read_bytes()).get("review_protocol") == "human_visual_v1":
        raise ValueError("Use the review viewer and import command to preserve human-review provenance")
    labels = _labels(packet, items, manifest_hash)
    if item_id is not None and not any(item["item_id"] == item_id for item in items):
        raise ValueError("Unknown item_id")
    selected = [item for item in items if item["item_id"] == item_id] if item_id else [
        item for item in items if item["item_id"] not in labels
    ]
    for item in selected:
        print(f"Item {item['item_id']}")
        try:
            answer = input("Supplied label code, ? for unknown, q to save and stop: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("Stopped; earlier answers remain saved.")
            return
        if answer == "q":
            return
        if not answer:
            raise ValueError("Empty answer; no new label was saved")
        # Source files are hashed on entry/report; do not rescan them per answer.
        if _sha256(packet / "manifest.json") != manifest_hash or _labels(packet, items, manifest_hash) != labels:
            raise ValueError("Packet or labels changed during entry; restart with one writer")
        labels[item["item_id"]] = {"item_id": item["item_id"], "source_sha256": item["source_sha256"],
                                   "manifest_sha256": manifest_hash, "label": None if answer == "?" else answer}
        _atomic_write(packet / "labels.jsonl", "".join(
            json.dumps(labels[row["item_id"]], sort_keys=True) + "\n"
            for row in items if row["item_id"] in labels
        ))
        print("Saved.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Copy exact source PNGs into an offline human review viewer")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("packet", type=Path)
    ingest = commands.add_parser("import", help="Validate and import a human review progress export")
    ingest.add_argument("packet", type=Path)
    ingest.add_argument("response", type=Path)
    record = commands.add_parser("record", help="Enter supplied labels; resume or correct one item")
    record.add_argument("packet", type=Path)
    record.add_argument("item_id", nargs="?", help="Optional exact item ID to correct")
    report = commands.add_parser("report", help="Validate bindings and save a label-consistency report")
    report.add_argument("packet", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            print(json.dumps(prepare_review(args.source, args.packet), sort_keys=True))
            return
        if args.command == "import":
            import_review(args.packet, args.response)
        if args.command == "record":
            record_labels(args.packet, args.item_id)
        result = audit_labels(args.packet)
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
