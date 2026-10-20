"""Record supplied labels and audit frozen group assignments using metadata only.

No images are decoded and no embeddings, models or similarity scores are used.
A label is supplied by the reviewer; this tool does not establish its correctness.
Use one writer per packet. Raw labels are private, durable evaluation data.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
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


def audit_labels(packet: Path, *, assignments: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Score frozen groups or new predictions for the exact same source set.

    Supplied predictions use manifest item metadata, never replacement labels.
    Crop labels do not supply visit boundaries or prove reviewer independence.
    """
    items, manifest_hash = _packet(packet)
    labels = _labels(packet, items, manifest_hash)
    if assignments is not None:
        sources = {item["item_id"]: item["source_sha256"] for item in items}
        predicted = {}
        for item in assignments:
            if not isinstance(item, dict) or set(item) != {"item_id", "group_id", "source_sha256"}:
                raise ValueError("Each prediction requires item_id, group_id and source_sha256 only")
            if any(not isinstance(value, str) or not value.strip() for value in item.values()):
                raise ValueError("Prediction metadata must contain nonempty strings")
            identifier = item["item_id"]
            if identifier in predicted or sources.get(identifier) != item["source_sha256"]:
                raise ValueError("Predictions repeat an item or differ from frozen source images")
            predicted[identifier] = item
        if predicted.keys() != sources.keys():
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
    for group, identifiers in sorted(groups.items()):
        supplied = [labels.get(identifier, {}).get("label") for identifier in identifiers]
        known = {label for label in supplied if label is not None}
        unresolved = sum(label is None for label in supplied)
        if len(known) > 1:
            mixed.append({"group_id": group, "labels": sorted(known), "unresolved_items": unresolved})
        complete += len(known) == 1 and unresolved == 0
    unknown = sum(row["label"] is None for row in labels.values())
    return {
        "manifest_sha256": manifest_hash,
        "assignment_basis": "current_predictions" if assignments is not None else "frozen_packet",
        "assignments_sha256": hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "labels_sha256": _sha256(packet / "labels.jsonl") if labels else None,
        "review_status": "complete" if len(labels) - unknown == len(items) else "partial" if labels else "unreviewed",
        "items": len(items), "groups": len(groups),
        "labeled_items": len(labels) - unknown, "unknown_items": unknown,
        "pending_items": [item["item_id"] for item in items if item["item_id"] not in labels],
        "complete_single_label_groups": complete,
        "mixed_groups": mixed,
        "labels_in_multiple_groups": [
            {"label": label, "group_ids": sorted(identifiers)}
            for label, identifiers in sorted(groups_per_label.items()) if len(identifiers) > 1
        ],
        "scope": "Consistency of supplied labels against source-bound assignments only. "
                 "Unknown and pending items cannot establish group purity. "
                 "Labels are not inferred or independently verified by this tool. "
                 "Crop labels do not supply visit boundaries. "
                 "This is not an identity-recognition or population-accuracy result.",
    }


def record_labels(packet: Path, item_id: str | None = None) -> None:
    items, manifest_hash = _packet(packet)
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
    record = commands.add_parser("record", help="Enter supplied labels; resume or correct one item")
    record.add_argument("packet", type=Path)
    record.add_argument("item_id", nargs="?", help="Optional exact item ID to correct")
    report = commands.add_parser("report", help="Validate bindings and save a label-consistency report")
    report.add_argument("packet", type=Path)
    args = parser.parse_args()
    try:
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
                      "mixed_groups_in_labeled_subset": len(result["mixed_groups"]) if result["labeled_items"] else None,
                      "labels_in_multiple_groups": len(result["labels_in_multiple_groups"]) if result["labeled_items"] else None}, sort_keys=True))


if __name__ == "__main__":
    main()
