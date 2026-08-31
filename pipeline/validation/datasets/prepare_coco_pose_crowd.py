from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
import zipfile


ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = Path(__file__).with_name("coco_pose_crowd.json")
DEFAULT_CACHE = ROOT / "data" / "benchmarks" / "coco_pose_crowd"
USER_AGENT = "SmartCampus-validation/1.0"


def _load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=target.parent, suffix=".part") as temp:
        temp_path = Path(temp.name)
    try:
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=60) as response, temp_path.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if temp_path.stat().st_size <= 0:
            raise RuntimeError(f"downloaded empty file from {url}")
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)


def _ensure_annotation(cache: Path, manifest: dict, keep_downloads: bool) -> Path:
    annotation = manifest["annotation"]
    target = cache / "annotations" / annotation["filename"]
    expected_sha = str(annotation["sha256"])
    if target.is_file() and _sha256(target) == expected_sha:
        return target

    downloads = cache / "_downloads"
    archive = downloads / "annotations_trainval2017.zip"
    if not archive.is_file():
        print(f"downloading COCO annotations -> {archive}", flush=True)
        _download(str(annotation["archive_url"]), archive)

    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        member = str(annotation["archive_member"])
        with bundle.open(member) as source, tempfile.NamedTemporaryFile(
            delete=False,
            dir=target.parent,
            suffix=".part",
        ) as temp:
            shutil.copyfileobj(source, temp, length=1024 * 1024)
            temp_path = Path(temp.name)
    try:
        actual_sha = _sha256(temp_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"COCO annotation checksum mismatch: expected {expected_sha}, got {actual_sha}"
            )
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)

    if not keep_downloads:
        archive.unlink(missing_ok=True)
        try:
            downloads.rmdir()
        except OSError:
            pass
    return target


def _missing_images(cache: Path, manifest: dict) -> list[str]:
    images_dir = cache / "images"
    return [
        filename
        for filename in manifest["images"]
        if not (images_dir / filename).is_file() or (images_dir / filename).stat().st_size <= 0
    ]


def _ensure_images(cache: Path, manifest: dict, workers: int) -> None:
    missing = _missing_images(cache, manifest)
    if not missing:
        return
    images_dir = cache / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    template = str(manifest["image_url_template"])
    print(f"downloading {len(missing)} COCO benchmark image(s)", flush=True)

    def fetch(filename: str) -> str:
        _download(template.format(filename=filename), images_dir / filename)
        return filename

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fetch, filename): filename for filename in missing}
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 10 == 0 or completed == len(missing):
                print(f"images {completed}/{len(missing)}", flush=True)


def _write_local_manifest(cache: Path, manifest: dict, annotation_path: Path) -> None:
    payload = {
        "schema_version": 1,
        "dataset": manifest["name"],
        "tracked_manifest": str(MANIFEST_PATH.relative_to(ROOT)).replace("\\", "/"),
        "annotation_sha256": _sha256(annotation_path),
        "image_count": len(manifest["images"]),
        "images": list(manifest["images"]),
    }
    (cache / "subset_manifest.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def cache_status(cache: Path, manifest: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    annotation = manifest["annotation"]
    annotation_path = cache / "annotations" / annotation["filename"]
    if not annotation_path.is_file():
        reasons.append("annotation missing")
    elif _sha256(annotation_path) != str(annotation["sha256"]):
        reasons.append("annotation checksum mismatch")
    missing = _missing_images(cache, manifest)
    if missing:
        reasons.append(f"{len(missing)} of {len(manifest['images'])} images missing")
    return not reasons, reasons


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the fixed SmartCampus COCO pose-crowd validation subset."
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--check", action="store_true", help="Only verify whether the cache is ready.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel image downloads.")
    parser.add_argument(
        "--keep-downloads",
        action="store_true",
        help="Keep the 2017 annotation archive after extracting the keypoint JSON.",
    )
    args = parser.parse_args()

    cache = args.cache.resolve()
    manifest = _load_manifest()
    ready, reasons = cache_status(cache, manifest)
    if args.check:
        if ready:
            print(f"READY {cache} ({len(manifest['images'])} images)")
            return 0
        print(f"NOT READY {cache}: {'; '.join(reasons)}")
        return 1

    cache.mkdir(parents=True, exist_ok=True)
    annotation_path = _ensure_annotation(cache, manifest, args.keep_downloads)
    _ensure_images(cache, manifest, args.workers)
    ready, reasons = cache_status(cache, manifest)
    if not ready:
        raise RuntimeError("dataset preparation incomplete: " + "; ".join(reasons))
    _write_local_manifest(cache, manifest, annotation_path)
    print(f"READY {cache} ({len(manifest['images'])} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
