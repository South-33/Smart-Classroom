from __future__ import annotations


def recording_doorway_relevant(
    camera_role: str,
    bbox: tuple[int, int, int, int],
    frame_size: tuple[int, int],
) -> bool:
    """Return whether a current camera-local track merits high-FPS recording.

    This is production recording policy, not passage inference.  Keep it in the
    runtime package so the live engine does not need to import retired passage
    code merely to decide whether a doorway observation is worth recording.
    """

    width, height = frame_size
    if width <= 0 or height <= 0:
        return False
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) * 0.5 / width
    foot_y = y2 / height
    box_height = max(0, y2 - y1) / height
    role = str(camera_role).strip().lower()
    if role == "inside":
        # Pose now runs broadly on the shared full frame, so pose presence is
        # not doorway evidence. Keep the recording trigger geometric.
        return box_height >= 0.60 and foot_y >= 0.95
    if role == "outside":
        return box_height >= 0.40 and foot_y >= 0.95 and center_x >= 0.50
    return False
