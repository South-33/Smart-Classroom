"""Build a preregistered Market-1501 appearance cache excluding prior transfer IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from smartcampus.person.archive.personvit_encoder import PersonViTEncoder


_MARKET_NAME = re.compile(r"^(?P<pid>-?\d+)_c(?P<camera>\d+)")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _excluded_person_ids(plan: dict[str, Any]) -> set[int]:
    excluded: set[int] = set()
    for source in plan["exclude_manifests"]:
        path = Path(source["path"])
        if _sha256(path) != str(source["sha256"]):
            raise RuntimeError(f"exclusion manifest hash changed: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        person_ids_field = source.get("person_ids_field")
        if person_ids_field is not None:
            values = manifest.get(str(person_ids_field))
            if not isinstance(values, list):
                raise RuntimeError(
                    f"exclusion source field {person_ids_field!r} is not a list: {path}"
                )
            excluded.update(int(value) for value in values)
        else:
            excluded.update(int(item["person_id"]) for item in manifest["identities"])
    return excluded


def _verify_source_archive(plan: dict[str, Any]) -> dict[str, Any] | None:
    source = plan.get("source_archive")
    if source is None:
        return None
    path = Path(source["path"])
    expected = str(source["sha256"]).lower()
    actual = _sha256(path)
    if actual != expected:
        raise RuntimeError(f"source archive hash changed: {path}")
    return {
        "path": str(path),
        "sha256": actual,
    }


def _identity_camera_paths(root: Path) -> dict[int, dict[int, list[Path]]]:
    by_identity: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.glob("*.jpg")):
        match = _MARKET_NAME.match(path.name)
        if match is None:
            continue
        person_id = int(match.group("pid"))
        if person_id <= 0:
            continue
        camera_id = int(match.group("camera"))
        by_identity[person_id][camera_id].append(path)
    return by_identity


def _select_person_ids(
    plan: dict[str, Any],
    person_ids: Sequence[int],
) -> list[dict[str, Any]]:
    """Resolve a fixed identity list to deterministic cameras and image names."""

    _verify_source_archive(plan)
    root = Path(plan["dataset_root"])
    frames_per_camera = int(plan["selection_rule"]["require_frames_per_camera"])
    excluded = _excluded_person_ids(plan)
    by_identity = _identity_camera_paths(root)

    selected: list[dict[str, Any]] = []
    for raw_person_id in person_ids:
        person_id = int(raw_person_id)
        if person_id in excluded:
            raise RuntimeError(f"boundary identity is present in an exclusion manifest: {person_id}")
        camera_map = by_identity.get(person_id)
        if camera_map is None:
            raise RuntimeError(f"boundary identity is missing from dataset: {person_id}")
        cameras = [
            camera_id
            for camera_id, paths in sorted(camera_map.items())
            if len(paths) >= frames_per_camera
        ]
        if len(cameras) < 2:
            raise RuntimeError(
                f"boundary identity no longer meets the two-camera frame requirement: {person_id}"
            )
        chosen = cameras[:2]
        selected.append(
            {
                "person_id": person_id,
                "camera_ids": chosen,
                "images": [
                    [path.name for path in sorted(camera_map[camera_id])[:frames_per_camera]]
                    for camera_id in chosen
                ],
            }
        )
    return selected


def census(plan: dict[str, Any]) -> dict[str, Any]:
    """Count unused two-camera identities without embedding or scoring anything."""

    root = Path(plan["dataset_root"])
    rule = plan["selection_rule"]
    frames_per_camera = int(rule["require_frames_per_camera"])
    source_archive = _verify_source_archive(plan)
    excluded = _excluded_person_ids(plan)
    by_identity = _identity_camera_paths(root)
    unused = sorted(person_id for person_id in by_identity if person_id not in excluded)

    thresholds = sorted(
        {
            1,
            frames_per_camera,
            *(int(value) for value in plan.get("census_frames_per_camera", ())),
        }
    )
    eligibility: dict[str, dict[str, Any]] = {}
    for threshold in thresholds:
        eligible = [
            person_id
            for person_id in unused
            if sum(
                len(paths) >= threshold
                for paths in by_identity[person_id].values()
            )
            >= 2
        ]
        eligibility[str(threshold)] = {
            "identity_count": len(eligible),
            "person_ids": eligible,
        }

    eligible_person_ids = eligibility[str(frames_per_camera)]["person_ids"]
    boundary_rule = dict(plan.get("boundary_rule") or {})
    boundary: dict[str, Any] | None = None
    if boundary_rule:
        minimum = int(boundary_rule["minimum_eligible_identities_to_continue"])
        numerator = int(boundary_rule["train_fraction_numerator"])
        denominator = int(boundary_rule["train_fraction_denominator"])
        minimum_holdout = int(boundary_rule["minimum_holdout_identities"])
        if numerator <= 0 or denominator <= 0 or numerator >= denominator:
            raise ValueError("boundary train fraction must be between zero and one")
        capacity_passed = len(eligible_person_ids) >= minimum
        train_count = (len(eligible_person_ids) * numerator) // denominator
        holdout_count = len(eligible_person_ids) - train_count
        if holdout_count < minimum_holdout:
            capacity_passed = False
        boundary = {
            "capacity_passed": capacity_passed,
            "minimum_eligible_identities_to_continue": minimum,
            "minimum_holdout_identities": minimum_holdout,
            "train_identity_count": train_count if capacity_passed else 0,
            "holdout_identity_count": holdout_count if capacity_passed else 0,
            "train_person_ids": eligible_person_ids[:train_count] if capacity_passed else [],
            "holdout_person_ids": eligible_person_ids[train_count:] if capacity_passed else [],
            "blocked_reason": None
            if capacity_passed
            else str(boundary_rule.get("if_capacity_fails") or "capacity gate failed"),
        }

    report = {
        "dataset_root": str(root),
        "positive_identity_count": len(by_identity),
        "excluded_identity_count": len(excluded),
        "exclusion_provenance_identity_count": len(excluded),
        "excluded_present_identity_count": len(set(by_identity) & excluded),
        "unused_identity_count": len(unused),
        "unused_person_ids": unused,
        "require_frames_per_camera": frames_per_camera,
        "eligible_identity_count": len(eligible_person_ids),
        "eligible_person_ids": eligible_person_ids,
        "eligibility_by_frames_per_camera": eligibility,
    }
    if source_archive is not None:
        report["source_archive"] = source_archive
    if boundary is not None:
        report["boundary"] = boundary
    return report


def _select(plan: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(plan["dataset_root"])
    rule = plan["selection_rule"]
    frames_per_camera = int(rule["require_frames_per_camera"])
    count = int(rule["take_first_n_eligible_after_exclusion"])
    excluded = _excluded_person_ids(plan)

    by_identity = _identity_camera_paths(root)

    selected: list[dict[str, Any]] = []
    for person_id, camera_map in sorted(by_identity.items()):
        if person_id in excluded:
            continue
        cameras = [
            camera_id
            for camera_id, paths in sorted(camera_map.items())
            if len(paths) >= frames_per_camera
        ]
        if len(cameras) < 2:
            continue
        chosen = cameras[:2]
        selected.append(
            {
                "person_id": person_id,
                "camera_ids": chosen,
                "images": [
                    [path.name for path in sorted(camera_map[camera_id])[:frames_per_camera]]
                    for camera_id in chosen
                ],
            }
        )
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(f"preregistered selection requires {count} identities, found {len(selected)}")
    return selected


def boundary_selection(
    *,
    plan_path: Path,
    census_path: Path,
    split: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Load a frozen census split and revalidate it against the hash-bound source."""

    if split not in {"train", "holdout"}:
        raise ValueError("split must be 'train' or 'holdout'")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    frozen = json.loads(census_path.read_text(encoding="utf-8"))
    plan_sha = _sha256(plan_path)
    if str(frozen.get("selection_plan_sha256") or "").lower() != plan_sha:
        raise RuntimeError("boundary census does not match selection plan hash")
    boundary = frozen.get("boundary") or {}
    if not bool(boundary.get("capacity_passed")):
        raise RuntimeError("boundary census did not pass its capacity gate")

    current = census(plan)
    if current["eligible_person_ids"] != frozen.get("eligible_person_ids"):
        raise RuntimeError("eligible identity population changed after the frozen census")
    current_boundary = current.get("boundary") or {}
    for key in ("train_person_ids", "holdout_person_ids"):
        if current_boundary.get(key) != boundary.get(key):
            raise RuntimeError("train/holdout boundary changed after the frozen census")

    person_ids = [int(value) for value in boundary[f"{split}_person_ids"]]
    selected = _select_person_ids(plan, person_ids)
    expected_count = int(boundary[f"{split}_identity_count"])
    if len(selected) != expected_count:
        raise RuntimeError(
            f"frozen {split} split requires {expected_count} identities, found {len(selected)}"
        )
    return plan, selected, frozen


def _preprocess(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise RuntimeError(f"could not read Market image {path}")
    crop = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    crop = (crop / 255.0 - 0.5) / 0.5
    return np.transpose(crop, (2, 0, 1))


def _embed_paths(
    encoder: PersonViTEncoder,
    paths: Sequence[Path],
    *,
    batch_size: int,
) -> np.ndarray:
    result = np.empty((len(paths), 384), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        batch = np.asarray([_preprocess(path) for path in batch_paths], dtype=np.float32)
        embedded = np.asarray(
            encoder.session.run(["embeddings"], {"images": batch})[0],
            dtype=np.float32,
        )
        embedded /= np.maximum(np.linalg.norm(embedded, axis=1, keepdims=True), 1e-12)
        result[start : start + len(batch_paths)] = embedded
    return result


def build(
    *,
    plan_path: Path,
    model_path: Path,
    output_npz: Path,
    output_manifest: Path,
    batch_size: int,
) -> dict[str, Any]:
    from smartcampus.person.archive.personvit_encoder import PersonViTEncoder

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    selected = _select(plan)
    root = Path(plan["dataset_root"])
    frames_per_camera = int(plan["selection_rule"]["require_frames_per_camera"])
    ordered_paths = [
        root / image_name
        for item in selected
        for images in item["images"]
        for image_name in images
    ]
    encoder = PersonViTEncoder(model_path)
    flat = _embed_paths(encoder, ordered_paths, batch_size=batch_size)
    embeddings = flat.reshape(len(selected), 2, frames_per_camera, 384)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        embeddings=embeddings,
        person_ids=np.asarray([item["person_id"] for item in selected], dtype=np.int32),
        camera_ids=np.asarray([item["camera_ids"] for item in selected], dtype=np.int16),
    )
    manifest = {
        "schema_version": 1,
        "selection_plan": str(plan_path),
        "selection_plan_sha256": _sha256(plan_path),
        "dataset": "Market-1501 bounding_box_test",
        "dataset_root": str(root),
        "identity_count": len(selected),
        "frames_per_camera": frames_per_camera,
        "embedding_shape": list(embeddings.shape),
        "model": encoder.metadata,
        "model_sha256": _sha256(model_path),
        "npz_sha256": _sha256(output_npz),
        "identities": selected,
        "batch_size": batch_size,
    }
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_boundary_cache(
    *,
    plan_path: Path,
    census_path: Path,
    split: str,
    model_path: Path,
    output_npz: Path,
    output_manifest: Path,
    batch_size: int,
) -> dict[str, Any]:
    """Embed one frozen boundary split without evaluating relation quality."""

    from smartcampus.person.archive.personvit_encoder import PersonViTEncoder

    plan, selected, _ = boundary_selection(
        plan_path=plan_path,
        census_path=census_path,
        split=split,
    )
    root = Path(plan["dataset_root"])
    frames_per_camera = int(plan["selection_rule"]["require_frames_per_camera"])
    ordered_paths = [
        root / image_name
        for item in selected
        for images in item["images"]
        for image_name in images
    ]
    encoder = PersonViTEncoder(model_path)
    flat = _embed_paths(encoder, ordered_paths, batch_size=batch_size)
    embeddings = flat.reshape(len(selected), 2, frames_per_camera, 384)
    image_names = np.asarray(
        [item["images"] for item in selected],
        dtype=np.str_,
    )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        embeddings=embeddings,
        person_ids=np.asarray([item["person_id"] for item in selected], dtype=np.int32),
        camera_ids=np.asarray([item["camera_ids"] for item in selected], dtype=np.int16),
        image_names=image_names,
    )
    manifest = {
        "schema_version": 1,
        "selection_plan": str(plan_path),
        "selection_plan_sha256": _sha256(plan_path),
        "boundary_census": str(census_path),
        "boundary_census_sha256": _sha256(census_path),
        "split": split,
        "dataset": f"Market-1501 {root.name}",
        "dataset_root": str(root),
        "identity_count": len(selected),
        "frames_per_camera": frames_per_camera,
        "embedding_shape": list(embeddings.shape),
        "model": encoder.metadata,
        "model_sha256": _sha256(model_path),
        "npz_sha256": _sha256(output_npz),
        "identities": selected,
        "batch_size": batch_size,
    }
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-npz", type=Path)
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--census-only", action="store_true")
    parser.add_argument("--census-output", type=Path)
    parser.add_argument("--boundary-census", type=Path)
    parser.add_argument("--boundary-split", choices=("train", "holdout"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.census_only:
        report = census(plan)
        report = {
            "schema_version": 1,
            "selection_plan": str(args.plan),
            "selection_plan_sha256": _sha256(args.plan),
            **report,
        }
        if args.census_output is not None:
            args.census_output.parent.mkdir(parents=True, exist_ok=True)
            args.census_output.write_text(
                json.dumps(report, indent=2) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(report, indent=2))
        return
    if args.boundary_census is not None or args.boundary_split is not None:
        if args.boundary_census is None or args.boundary_split is None:
            parser.error("--boundary-census and --boundary-split must be provided together")
        if args.model is None or args.output_npz is None or args.output_manifest is None:
            parser.error("boundary cache build requires --model, --output-npz, and --output-manifest")
        report = build_boundary_cache(
            plan_path=args.plan,
            census_path=args.boundary_census,
            split=args.boundary_split,
            model_path=args.model,
            output_npz=args.output_npz,
            output_manifest=args.output_manifest,
            batch_size=args.batch_size,
        )
        print(
            json.dumps(
                {
                    "split": report["split"],
                    "identity_count": report["identity_count"],
                    "embedding_shape": report["embedding_shape"],
                    "npz_sha256": report["npz_sha256"],
                },
                indent=2,
            )
        )
        return
    if args.model is None or args.output_npz is None or args.output_manifest is None:
        parser.error("--model, --output-npz, and --output-manifest are required unless --census-only")
    report = build(
        plan_path=args.plan,
        model_path=args.model,
        output_npz=args.output_npz,
        output_manifest=args.output_manifest,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "identity_count": report["identity_count"],
                "embedding_shape": report["embedding_shape"],
                "first_person_id": report["identities"][0]["person_id"],
                "last_person_id": report["identities"][-1]["person_id"],
                "npz_sha256": report["npz_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
