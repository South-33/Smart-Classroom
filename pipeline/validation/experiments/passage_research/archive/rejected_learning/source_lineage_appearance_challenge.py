"""Frozen transfer challenge for appearance-conditioned raw-source deduplication.

This does not score passage events. It isolates one candidate assumption: when
the same raw tracker lineage is presented again within the dedup window, can
PersonViT source appearance separate a same-person fragment from a different
person inheriting that raw ID? The plan and identities must be frozen before
any similarity values are inspected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from smartcampus.passage.v30 import AppearancePassageReconciler

from .research_candidate_profile import load_research_candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_path(entry: dict[str, Any], *, label: str) -> Path:
    path = Path(str(entry.get("path") or ""))
    expected = str(entry.get("sha256") or "").strip().lower()
    if not path.is_file() or len(expected) != 64:
        raise RuntimeError(f"invalid frozen {label} artifact")
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(f"frozen {label} hash changed: expected {expected}, got {actual}")
    return path


def _score(
    first: Sequence[np.ndarray],
    second: Sequence[np.ndarray],
    *,
    top_k: int,
) -> float:
    value = AppearancePassageReconciler._score(first, second, top_k=top_k)
    if value is None:
        raise RuntimeError("appearance challenge produced an empty gallery")
    return float(value)


def evaluate(*, plan_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    if int(plan.get("schema_version", 0)) != 1:
        raise RuntimeError("unsupported lineage appearance challenge schema")
    if str(plan.get("status") or "") != "frozen_lineage_appearance_challenge":
        raise RuntimeError("lineage appearance challenge is not frozen")
    if not bool(plan.get("created_before_similarity_analysis")):
        raise RuntimeError("challenge must be frozen before similarity analysis")

    candidate_path = _checked_path(dict(plan["candidate"]), label="candidate")
    cache_path = _checked_path(dict(plan["appearance_cache"]), label="appearance cache")
    _checked_path(dict(plan["appearance_manifest"]), label="appearance manifest")
    evaluator_path = _checked_path(dict(plan["evaluator"]), label="evaluator")
    if evaluator_path.resolve() != Path(__file__).resolve():
        raise RuntimeError("challenge plan points at a different evaluator")

    candidate, candidate_provenance = load_research_candidate(
        candidate_path,
        require_frozen=True,
    )
    entry_gate = candidate["physical_entry_gate"]
    exit_gate = candidate["physical_exit_gate"]
    entry_threshold = float(entry_gate["lineage_source_dedup_similarity_threshold"])
    exit_threshold = float(exit_gate["lineage_source_dedup_similarity_threshold"])
    if entry_threshold != exit_threshold:
        raise RuntimeError("challenge requires one shared source-dedup appearance threshold")
    threshold = entry_threshold
    top_k = int(candidate["passage_pairing"]["personvit_top_k"])

    payload = np.load(cache_path)
    embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    person_ids = np.asarray(payload["person_ids"], dtype=np.int64)
    if embeddings.ndim != 4 or embeddings.shape[1] != 2 or embeddings.shape[3] != 384:
        raise RuntimeError(f"unexpected appearance cache shape: {embeddings.shape}")
    if len(person_ids) != len(embeddings):
        raise RuntimeError("appearance cache person_ids do not match embeddings")

    protocol = dict(plan["protocol"])
    if int(protocol["frames_per_camera"]) != int(embeddings.shape[2]):
        raise RuntimeError("frozen protocol frame count does not match appearance cache")
    cameras = tuple(int(value) for value in protocol["camera_axes"])
    partitions = tuple(dict(value) for value in protocol["same_person_partitions"])
    if str(protocol["different_person_pairing"]) != "all_unordered_pairs":
        raise RuntimeError("unsupported different-person pairing protocol")

    same_person_cases: list[dict[str, Any]] = []
    for identity_index, person_id in enumerate(person_ids):
        for camera_axis in cameras:
            sequence = embeddings[identity_index, camera_axis]
            for partition_index, partition in enumerate(partitions):
                history_indices = [int(value) for value in partition["history_frames"]]
                fragment_indices = [int(value) for value in partition["fragment_frames"]]
                score = _score(
                    [sequence[index] for index in history_indices],
                    [sequence[index] for index in fragment_indices],
                    top_k=top_k,
                )
                same_person_cases.append(
                    {
                        "identity_index": identity_index,
                        "person_id": int(person_id),
                        "camera_axis": camera_axis,
                        "partition_index": partition_index,
                        "similarity": score,
                        "dedup_would_suppress": score >= threshold,
                    }
                )

    different_person_cases: list[dict[str, Any]] = []
    for left in range(len(embeddings)):
        for right in range(left + 1, len(embeddings)):
            for camera_axis in cameras:
                score = _score(
                    list(embeddings[left, camera_axis]),
                    list(embeddings[right, camera_axis]),
                    top_k=top_k,
                )
                different_person_cases.append(
                    {
                        "left_identity_index": left,
                        "right_identity_index": right,
                        "left_person_id": int(person_ids[left]),
                        "right_person_id": int(person_ids[right]),
                        "camera_axis": camera_axis,
                        "similarity": score,
                        "dedup_would_false_suppress": score >= threshold,
                    }
                )

    same_misses = [item for item in same_person_cases if not item["dedup_would_suppress"]]
    different_false_suppression = [
        item for item in different_person_cases if item["dedup_would_false_suppress"]
    ]
    same_miss_fraction = len(same_misses) / max(1, len(same_person_cases))
    different_false_fraction = len(different_false_suppression) / max(
        1, len(different_person_cases)
    )
    criteria = dict(plan["success_criteria"])
    checks = {
        "maximum_same_person_dedup_miss_fraction": {
            "required": float(criteria["maximum_same_person_dedup_miss_fraction"]),
            "actual": same_miss_fraction,
        },
        "maximum_different_person_false_suppress_fraction": {
            "required": float(criteria["maximum_different_person_false_suppress_fraction"]),
            "actual": different_false_fraction,
        },
    }
    for check in checks.values():
        check["passed"] = float(check["actual"]) <= float(check["required"])

    same_sorted = sorted(same_person_cases, key=lambda item: float(item["similarity"]))
    different_sorted = sorted(
        different_person_cases,
        key=lambda item: float(item["similarity"]),
        reverse=True,
    )
    return {
        "schema_version": 1,
        "challenge_id": str(plan["challenge_id"]),
        "frozen_plan": {"path": str(plan_path), "sha256": _sha256(plan_path)},
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "profile_provenance": candidate_provenance,
        },
        "appearance_cache": {
            "path": str(cache_path),
            "sha256": _sha256(cache_path),
            "shape": list(embeddings.shape),
            "identity_count": len(embeddings),
        },
        "decision_rule": {"similarity_threshold": threshold, "top_k": top_k},
        "same_person_fragmentation": {
            "case_count": len(same_person_cases),
            "dedup_miss_count": len(same_misses),
            "dedup_miss_fraction": same_miss_fraction,
            "minimum_similarity": float(same_sorted[0]["similarity"]),
            "worst_cases": same_sorted[:20],
        },
        "different_person_raw_id_reuse": {
            "case_count": len(different_person_cases),
            "false_suppress_count": len(different_false_suppression),
            "false_suppress_fraction": different_false_fraction,
            "maximum_similarity": float(different_sorted[0]["similarity"]),
            "worst_cases": different_sorted[:20],
        },
        "acceptance": {
            "decision": "pass" if all(item["passed"] for item in checks.values()) else "fail",
            "checks": checks,
        },
        "limits": [
            "This isolates source-appearance deduplication and does not score end-to-end passage events.",
            "Market-1501 identities are transfer evidence, not installed-camera acceptance evidence.",
            "The forced same-raw-lineage condition is an adversarial assumption test, not a tracker frequency estimate.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(plan_path=args.plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"acceptance": report["acceptance"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
