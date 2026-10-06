from __future__ import annotations

import cv2
import numpy as np

from pipeline.production.recognition.profile_images import (
    delete_profile_image,
    load_profile_image,
    load_profile_images,
    profile_image_directory_signature,
    profile_image_path,
    PROFILE_IMAGE_MAX_SIDE,
    rename_profile_image,
    save_profile_image,
)


def test_profile_image_round_trip_is_bounded_and_label_safe(tmp_path) -> None:
    registry_path = tmp_path / "enrollment_registry.json"
    image = np.full((420, 280, 3), (20, 120, 220), dtype=np.uint8)

    path = save_profile_image("Alice / Example", image, registry_path=registry_path)

    assert path == profile_image_path("Alice / Example", registry_path=registry_path)
    assert path is not None and path.parent == tmp_path / "profile_images"
    assert path.is_file()
    decoded = load_profile_image("Alice / Example", registry_path=registry_path)
    assert decoded is not None
    assert max(decoded.shape[:2]) <= PROFILE_IMAGE_MAX_SIDE
    assert cv2.mean(decoded)[0] > 0


def test_profile_image_cache_loads_only_requested_labels_and_supports_rename_delete(tmp_path) -> None:
    registry_path = tmp_path / "enrollment_registry.json"
    image = np.full((32, 32, 3), 90, dtype=np.uint8)
    save_profile_image("Alice", image, registry_path=registry_path)
    before = profile_image_directory_signature(registry_path=registry_path)

    cached = load_profile_images(("Alice", "Missing"), registry_path=registry_path)
    assert cached["Alice"] is not None
    assert cached["Missing"] is None

    rename_profile_image("Alice", "Renamed", registry_path=registry_path)
    assert load_profile_image("Alice", registry_path=registry_path) is None
    assert load_profile_image("Renamed", registry_path=registry_path) is not None
    delete_profile_image("Renamed", registry_path=registry_path)
    assert load_profile_image("Renamed", registry_path=registry_path) is None
    assert profile_image_directory_signature(registry_path=registry_path) >= before
