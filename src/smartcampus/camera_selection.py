from __future__ import annotations

from collections.abc import Callable


def is_arducam_camera(camera: dict) -> bool:
    identifiers = (
        camera.get("profile_id"),
        camera.get("name"),
        camera.get("system_name_hint"),
    )
    normalized = " ".join(str(value or "").casefold() for value in identifiers)
    return "arducam" in normalized or "b0497" in normalized


def default_camera_indices(cameras: list[dict]) -> dict[str, int | None]:
    """Choose the inside camera as A and the outside Arducam as B."""
    if not cameras:
        return {"A": None, "B": None}

    def is_virtual(camera: dict) -> bool:
        name = str(camera.get("name") or "").casefold()
        return any(marker in name for marker in ("virtual", "obs camera", "manycam", "ndi video"))

    def first_matching(
        predicate: Callable[[dict], bool],
        *,
        exclude: set[int] | None = None,
    ) -> int | None:
        excluded = exclude or set()
        for camera in cameras:
            index = int(camera["index"])
            if index not in excluded and predicate(camera):
                return index
        return None

    secondary = first_matching(is_arducam_camera)
    if secondary is None:
        secondary = first_matching(lambda item: item.get("doorway_role") == "outside_cam")

    excluded = set() if secondary is None else {secondary}
    primary = first_matching(lambda item: item.get("doorway_role") == "inside_cam", exclude=excluded)
    if primary is None:
        primary = first_matching(
            lambda item: item.get("profile_id") not in {None, "", "default"} and not is_virtual(item),
            exclude=excluded,
        )
    if primary is None:
        primary = first_matching(lambda item: not is_virtual(item), exclude=excluded)
    if primary is None:
        primary = secondary if secondary is not None else int(cameras[0]["index"])

    if secondary == primary:
        secondary = None
    excluded = {primary}
    if secondary is None:
        secondary = first_matching(lambda item: item.get("doorway_role") == "outside_cam", exclude=excluded)
    if secondary is None:
        secondary = first_matching(
            lambda item: item.get("profile_id") not in {None, "", "default"} and not is_virtual(item),
            exclude=excluded,
        )
    if secondary is None:
        secondary = first_matching(lambda item: not is_virtual(item), exclude=excluded)
    return {"A": primary, "B": secondary}
