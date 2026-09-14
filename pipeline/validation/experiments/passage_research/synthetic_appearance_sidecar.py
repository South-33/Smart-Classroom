"""Build a runtime-safe synthetic PersonViT sidecar for passage research.

Synthetic actor identity is used only while assigning measured appearance
sequences to rendered people.  The written sidecar contains no actor IDs,
Market person IDs, crossing truth, or event labels.  Downstream models receive
only the same kind of camera-derived PersonViT embeddings production can
observe for one exact camera-local SFSORT track.

The scheduler intentionally mirrors the production endpoint-demand cadence
conservatively: every raw track bootstraps once, then refreshes at the frozen
100 ms cadence while the state-specific endpoint envelope is active and for
the existing decision hold.  The installed fixed-zone fallback is omitted
because schema-3 worlds randomize camera geometry; using the installed image
zones on those worlds would be an invalid simulator shortcut.  This therefore
under-samples, rather than over-samples, production appearance opportunities.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.v30_profile import V30_PROFILE
from smartcampus.passage.v30_runtime import V30_EMBED_INTERVAL_MS, V30_MAX_EMBED_BATCH

from .synthetic_scene_event_model import CacheData, load_cache


SIDECAR_SCHEMA_VERSION = 1
SCHEDULER_ID = "synthetic_endpoint_envelope_lower_bound_v1"
ROLE_TO_CAMERA_INDEX = {"inside": 0, "outside": 1}
ROLE_TO_CODE = {"inside": 0, "outside": 1}
CODE_TO_ROLE = {value: key for key, value in ROLE_TO_CODE.items()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_hash(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _normalized_rows(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(result, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(result / norms, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class MeasuredAppearanceBank:
    embeddings: np.ndarray
    path: Path
    sha256: str
    manifest_path: Path
    manifest_sha256: str
    model_sha256: str

    @property
    def identity_count(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def frames_per_camera(self) -> int:
        return int(self.embeddings.shape[2])


def load_measured_appearance_bank(npz_path: Path, manifest_path: Path) -> MeasuredAppearanceBank:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = str(manifest.get("npz_sha256", ""))
    actual_hash = _sha256(npz_path)
    if expected_hash and expected_hash != actual_hash:
        raise RuntimeError("appearance NPZ hash does not match its manifest")
    with np.load(npz_path, allow_pickle=False) as payload:
        embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    if embeddings.ndim != 4 or embeddings.shape[1] != 2 or embeddings.shape[-1] <= 0:
        raise ValueError(
            "appearance embeddings must have shape identities x 2 cameras x frames x dimensions"
        )
    if embeddings.shape[2] <= 0:
        raise ValueError("appearance bank must contain at least one frame per camera")
    return MeasuredAppearanceBank(
        embeddings=_normalized_rows(embeddings),
        path=npz_path,
        sha256=actual_hash,
        manifest_path=manifest_path,
        manifest_sha256=_sha256(manifest_path),
        model_sha256=str(manifest.get("model_sha256") or manifest.get("model", {}).get("model_sha256") or ""),
    )


def _distinct_identity_assignment(
    sample_id: str,
    actor_ids: Sequence[str],
    identity_count: int,
) -> dict[str, int]:
    if len(actor_ids) > identity_count:
        raise ValueError("world contains more actors than measured appearance identities")
    seed = int.from_bytes(
        hashlib.sha256(f"appearance-map-v1|{sample_id}".encode("utf-8")).digest()[:8],
        "big",
    )
    selected = random.Random(seed).sample(range(identity_count), len(actor_ids))
    return dict(zip(sorted(actor_ids), selected, strict=True))


def _observation_actor_map(label_record: Mapping[str, Any]) -> dict[tuple[str, int, int], str]:
    rows = label_record.get("labels", {}).get("track_observations")
    if not isinstance(rows, list):
        raise RuntimeError(
            f"{label_record.get('sample_id')} has no labels.track_observations; regenerate labels with schema-3 track supervision"
        )
    result: dict[tuple[str, int, int], str] = {}
    for row in rows:
        key = (str(row["slot_id"]), int(row["local_track_id"]), int(row["frame_index"]))
        actor_id = str(row["actor_id"])
        previous = result.setdefault(key, actor_id)
        if previous != actor_id:
            raise RuntimeError(f"ambiguous actor supervision for track observation {key}")
    return result


def _endpoint_envelope_relevant(observation: Mapping[str, Any]) -> bool:
    role = str(observation["camera_role"])
    if role not in ROLE_TO_CAMERA_INDEX:
        return False
    x1, y1, x2, y2 = (float(value) for value in observation["bbox"])
    width, height = (float(value) for value in observation["frame_size"])
    if width <= 0.0 or height <= 0.0:
        return False
    center_x = (x1 + x2) * 0.5 / width
    foot_y = y2 / height
    box_height = max(0.0, y2 - y1) / height
    endpoint = V30_PROFILE["endpoint_detector"]
    emerge = endpoint["emerge_any_role"]
    if (
        box_height >= float(emerge["minimum_max_box_height"])
        and foot_y >= float(emerge["minimum_max_foot_y"])
    ):
        return True
    approach = endpoint[f"{role}_approach"]
    return (
        box_height >= float(approach["minimum_max_box_height"])
        and foot_y >= float(approach["minimum_max_foot_y"])
        and (role != "outside" or center_x >= float(approach["minimum_max_center_x"]))
    )


def _schedule_world(
    runtime_record: Mapping[str, Any],
    label_record: Mapping[str, Any],
    bank: MeasuredAppearanceBank,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    if runtime_record["sample_id"] != label_record["sample_id"]:
        raise RuntimeError("runtime and label sample IDs are not aligned")
    actor_by_observation = _observation_actor_map(label_record)
    runtime_rows = list(runtime_record["runtime"]["observations"])
    actor_ids = sorted(set(actor_by_observation.values()))
    actor_to_identity = _distinct_identity_assignment(
        str(runtime_record["sample_id"]), actor_ids, bank.identity_count
    )
    frame_groups: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in runtime_rows:
        key = (str(row["slot_id"]), int(row["local_track_id"]), int(row["frame_index"]))
        if key not in actor_by_observation:
            raise RuntimeError(f"runtime observation lacks actor supervision: {key}")
        frame_groups[int(row["frame_index"])].append(row)

    last_embedding_ms: dict[tuple[str, int], float] = {}
    hot_until_ms: dict[tuple[str, int], float] = {}
    actor_role_updates: Counter[tuple[str, str]] = Counter()
    emitted: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    decision_hold_ms = float(V30_PROFILE["passage_pairing"]["decision_delay_ms"])
    source_history_ms = float(V30_PROFILE["appearance_gallery"]["source_history_ms"])

    for frame_index in sorted(frame_groups):
        candidates: list[tuple[tuple[float, float, str, int], Mapping[str, Any], str, str]] = []
        for row in sorted(
            frame_groups[frame_index],
            key=lambda item: (str(item["slot_id"]), int(item["local_track_id"])),
        ):
            slot_id = str(row["slot_id"])
            track_id = int(row["local_track_id"])
            role = str(row["camera_role"])
            timestamp_ms = float(row["timestamp_ms"])
            key = (slot_id, track_id)
            if _endpoint_envelope_relevant(row):
                hot_until_ms[key] = max(
                    hot_until_ms.get(key, float("-inf")),
                    timestamp_ms + decision_hold_ms,
                )
            last = last_embedding_ms.get(key)
            age_ms = float("inf") if last is None else max(0.0, timestamp_ms - last)
            if last is not None and age_ms < V30_EMBED_INTERVAL_MS - 1e-9:
                continue
            bootstrap = last is None
            hot = timestamp_ms <= hot_until_ms.get(key, float("-inf"))
            cold = age_ms >= source_history_ms - 1e-9
            if not bootstrap and not hot and not cold:
                continue
            if bootstrap:
                tier = 0.0
                reason = "bootstrap"
            elif hot:
                tier = 1.0
                reason = "hot"
            else:
                tier = 2.0
                reason = "cold"
            actor_id = actor_by_observation[(slot_id, track_id, frame_index)]
            candidates.append(((tier, -age_ms, slot_id, track_id), row, actor_id, reason))
        candidates.sort(key=lambda item: item[0])
        stats["eligible"] += len(candidates)
        if len(candidates) > V30_MAX_EMBED_BATCH:
            stats["saturated_frames"] += 1
        for _priority, row, actor_id, reason in candidates[:V30_MAX_EMBED_BATCH]:
            slot_id = str(row["slot_id"])
            track_id = int(row["local_track_id"])
            role = str(row["camera_role"])
            timestamp_ms = float(row["timestamp_ms"])
            identity_index = actor_to_identity[actor_id]
            update_key = (actor_id, role)
            measured_frame = actor_role_updates[update_key] % bank.frames_per_camera
            actor_role_updates[update_key] += 1
            embedding = bank.embeddings[
                identity_index,
                ROLE_TO_CAMERA_INDEX[role],
                measured_frame,
            ]
            emitted.append(
                {
                    "slot_code": ROLE_TO_CODE[role],
                    "local_track_id": track_id,
                    "frame_index": int(row["frame_index"]),
                    "timestamp_ms": timestamp_ms,
                    "embedding": embedding,
                }
            )
            last_embedding_ms[(slot_id, track_id)] = timestamp_ms
            stats[reason] += 1
            stats["selected"] += 1
    stats["actors"] = len(actor_ids)
    stats["runtime_observations"] = len(runtime_rows)
    return emitted, stats


@dataclass(frozen=True, slots=True)
class AppearanceSidecar:
    sample_ids: tuple[str, ...]
    offsets: np.ndarray
    slot_codes: np.ndarray
    local_track_ids: np.ndarray
    frame_indices: np.ndarray
    timestamps_ms: np.ndarray
    embeddings: np.ndarray
    manifest: Mapping[str, Any]

    def sample_slice(self, sample_index: int) -> slice:
        return slice(int(self.offsets[sample_index]), int(self.offsets[sample_index + 1]))


def load_appearance_sidecar(npz_path: Path, manifest_path: Path) -> AppearanceSidecar:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = str(manifest["files"]["npz"]["sha256"])
    actual_hash = _sha256(npz_path)
    if expected_hash != actual_hash:
        raise RuntimeError("appearance sidecar NPZ hash does not match its manifest")
    with np.load(npz_path, allow_pickle=False) as payload:
        sample_ids = tuple(str(value) for value in payload["sample_ids"].tolist())
        offsets = np.asarray(payload["offsets"], dtype=np.int64)
        slot_codes = np.asarray(payload["slot_codes"], dtype=np.uint8)
        local_track_ids = np.asarray(payload["local_track_ids"], dtype=np.int32)
        frame_indices = np.asarray(payload["frame_indices"], dtype=np.int32)
        timestamps_ms = np.asarray(payload["timestamps_ms"], dtype=np.float32)
        embeddings = _normalized_rows(np.asarray(payload["embeddings"], dtype=np.float32))
    if len(offsets) != len(sample_ids) + 1:
        raise RuntimeError("appearance sidecar offsets do not align with sample IDs")
    if int(offsets[-1]) != len(embeddings):
        raise RuntimeError("appearance sidecar offsets do not cover all embeddings")
    return AppearanceSidecar(
        sample_ids=sample_ids,
        offsets=offsets,
        slot_codes=slot_codes,
        local_track_ids=local_track_ids,
        frame_indices=frame_indices,
        timestamps_ms=timestamps_ms,
        embeddings=embeddings,
        manifest=manifest,
    )


def build_sidecar(
    cache: CacheData,
    *,
    cache_dir: Path,
    bank: MeasuredAppearanceBank,
    output_npz: Path,
    output_manifest: Path,
) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    sample_ids: list[str] = []
    offsets = [0]
    totals: Counter[str] = Counter()
    for runtime_record, label_record in zip(cache.runtime_records, cache.label_records, strict=True):
        sample_id = str(runtime_record["sample_id"])
        rows, stats = _schedule_world(runtime_record, label_record, bank)
        sample_ids.append(sample_id)
        all_rows.extend(rows)
        offsets.append(len(all_rows))
        totals.update(stats)

    embedding_dim = int(bank.embeddings.shape[-1])
    if all_rows:
        embeddings = np.stack([row["embedding"] for row in all_rows]).astype(np.float32)
    else:
        embeddings = np.empty((0, embedding_dim), dtype=np.float32)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        sample_ids=np.asarray(sample_ids),
        offsets=np.asarray(offsets, dtype=np.int64),
        slot_codes=np.asarray([row["slot_code"] for row in all_rows], dtype=np.uint8),
        local_track_ids=np.asarray([row["local_track_id"] for row in all_rows], dtype=np.int32),
        frame_indices=np.asarray([row["frame_index"] for row in all_rows], dtype=np.int32),
        timestamps_ms=np.asarray([row["timestamp_ms"] for row in all_rows], dtype=np.float32),
        embeddings=embeddings,
    )

    manifest = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "purpose": "runtime-safe measured PersonViT appearance sidecar for synthetic passage research",
        "scheduler": {
            "id": SCHEDULER_ID,
            "bootstrap_every_raw_track": True,
            "hot_refresh_ms": float(V30_EMBED_INTERVAL_MS),
            "hot_hold_ms": float(V30_PROFILE["passage_pairing"]["decision_delay_ms"]),
            "cold_refresh_ms": float(V30_PROFILE["appearance_gallery"]["source_history_ms"]),
            "maximum_batch": int(V30_MAX_EMBED_BATCH),
            "endpoint_envelope_source": "smartcampus.passage.v30_profile.V30_PROFILE",
            "installed_zone_fallback_used": False,
            "note": "fixed installed image zones are intentionally omitted on randomized synthetic camera geometry",
        },
        "runtime_boundary": {
            "contains_actor_ids": False,
            "contains_market_person_ids": False,
            "contains_crossing_truth": False,
            "contains_event_labels": False,
            "sample_id_is_join_key_only": True,
            "model_may_use_raw_embedding_projection": False,
            "allowed_model_use": "cosine/gallery relation summaries only",
        },
        "source_cache": {
            "path": str(cache_dir),
            "split": cache.manifest["split"],
            "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
            "sample_ids_content_sha256": _content_hash(sample_ids),
            "worlds": len(sample_ids),
        },
        "measured_appearance_bank": {
            "path": str(bank.path),
            "sha256": bank.sha256,
            "manifest_path": str(bank.manifest_path),
            "manifest_sha256": bank.manifest_sha256,
            "model_sha256": bank.model_sha256,
            "identity_count": bank.identity_count,
            "frames_per_camera": bank.frames_per_camera,
            "embedding_dim": embedding_dim,
            "assignment": "distinct deterministic identity per synthetic actor within each world; assignment is not serialized",
            "camera_mapping": {"inside": 0, "outside": 1},
        },
        "stats": {key: int(value) for key, value in sorted(totals.items())},
        "files": {
            "npz": {
                "path": str(output_npz),
                "sha256": _sha256(output_npz),
                "appearance_observations": len(all_rows),
            }
        },
    }
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--appearance-npz", type=Path, required=True)
    parser.add_argument("--appearance-manifest", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    bank = load_measured_appearance_bank(args.appearance_npz, args.appearance_manifest)
    cache = load_cache(args.cache)
    manifest = build_sidecar(
        cache,
        cache_dir=args.cache,
        bank=bank,
        output_npz=args.output_npz,
        output_manifest=args.output_manifest,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
