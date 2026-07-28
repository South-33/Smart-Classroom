#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import json
from pathlib import Path

payload = json.loads(Path(".codex/jetson_runtime_config.json").read_text())
model = payload.get("model") or {}
camera = payload.get("camera") or {}
print(json.dumps({
    "model": {
        key: model.get(key)
        for key in (
            "preset_id",
            "yolo_model",
            "detector_max_side",
            "person_confidence",
            "face_det_size",
            "face_check_interval",
        )
    },
    "camera_profile_id": camera.get("profile_id"),
    "camera_profiles": {
        key: {
            field: value.get(field)
            for field in (
                "preferred_resolutions",
                "preferred_fps",
                "prefer_mjpeg",
                "gstreamer_mjpeg_decode",
                "fps",
                "forced_fps",
            )
        }
        for key, value in (camera.get("profiles") or {}).items()
        if key.startswith("jetson_")
    },
}, indent=2))
PY
