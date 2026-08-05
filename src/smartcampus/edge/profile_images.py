"""Small local profile-image cache shared by the two display clients.

The retained enrollment JPEGs in R2 remain the source of truth.  This module
stores only a small, derived frontal crop for the local LCD roster so display
clients never need network access or full-resolution enrollment media.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Iterable

import cv2
import numpy as np


PROFILE_IMAGE_DIR_NAME = "profile_images"
PROFILE_IMAGE_EXTENSION = ".jpg"
PROFILE_IMAGE_MAX_SIDE = 128
PROFILE_IMAGE_JPEG_QUALITY = 85
ROOT_DIR = Path(__file__).resolve().parents[3]


def default_profile_image_dir(registry_path: Path | None = None) -> Path:
    """Return the ignored runtime directory beside the enrollment registry."""
    if registry_path is not None:
        return registry_path.expanduser().resolve().parent / PROFILE_IMAGE_DIR_NAME
    return ROOT_DIR / "data" / "runtime" / PROFILE_IMAGE_DIR_NAME


def profile_image_path(
    label: str,
    *,
    registry_path: Path | None = None,
) -> Path:
    """Return a stable, label-safe path without putting the label in the filename."""
    digest = hashlib.sha256(label.strip().encode("utf-8")).hexdigest()[:24]
    return default_profile_image_dir(registry_path) / f"{digest}{PROFILE_IMAGE_EXTENSION}"


def _prepare_image(image: np.ndarray) -> np.ndarray | None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    image = np.asarray(image[:, :, :3])
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    side = min(height, width)
    if side <= 0:
        return None
    left = (width - side) // 2
    top = (height - side) // 2
    image = image[top : top + side, left : left + side]
    image = cv2.resize(
        image,
        (PROFILE_IMAGE_MAX_SIDE, PROFILE_IMAGE_MAX_SIDE),
        interpolation=cv2.INTER_AREA,
    )
    return np.ascontiguousarray(image)


def save_profile_image(
    label: str,
    image: np.ndarray,
    *,
    registry_path: Path | None = None,
) -> Path | None:
    """Atomically save a bounded JPEG; return None for an unusable crop."""
    prepared = _prepare_image(image)
    if prepared is None or not label.strip():
        return None
    encoded_ok, encoded = cv2.imencode(
        PROFILE_IMAGE_EXTENSION,
        prepared,
        [cv2.IMWRITE_JPEG_QUALITY, PROFILE_IMAGE_JPEG_QUALITY],
    )
    if not encoded_ok:
        return None

    target = profile_image_path(label, registry_path=registry_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(encoded.tobytes())
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, target)
        temporary_name = None
        return target
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def load_profile_image(
    label: str,
    *,
    registry_path: Path | None = None,
) -> np.ndarray | None:
    """Load one small BGR profile image, returning None for legacy identities."""
    path = profile_image_path(label, registry_path=registry_path)
    return cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None


def load_profile_images(
    labels: Iterable[str],
    *,
    registry_path: Path | None = None,
) -> dict[str, np.ndarray | None]:
    """Load each roster image once; callers should invoke this at roster changes."""
    result: dict[str, np.ndarray | None] = {}
    for raw_label in labels:
        label = str(raw_label).strip()
        if label and label not in result:
            result[label] = load_profile_image(label, registry_path=registry_path)
    return result


def profile_image_directory_signature(
    *,
    registry_path: Path | None = None,
) -> int:
    """Return a cheap change token for status-rate cache invalidation."""
    directory = default_profile_image_dir(registry_path)
    try:
        return directory.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def delete_profile_image(
    label: str,
    *,
    registry_path: Path | None = None,
) -> None:
    profile_image_path(label, registry_path=registry_path).unlink(missing_ok=True)


def rename_profile_image(
    old_label: str,
    new_label: str,
    *,
    registry_path: Path | None = None,
) -> None:
    old_path = profile_image_path(old_label, registry_path=registry_path)
    new_path = profile_image_path(new_label, registry_path=registry_path)
    if old_path == new_path or not old_path.is_file():
        return
    new_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(old_path, new_path)


__all__ = [
    "delete_profile_image",
    "default_profile_image_dir",
    "load_profile_image",
    "load_profile_images",
    "profile_image_directory_signature",
    "PROFILE_IMAGE_JPEG_QUALITY",
    "PROFILE_IMAGE_MAX_SIDE",
    "profile_image_path",
    "rename_profile_image",
    "save_profile_image",
]
