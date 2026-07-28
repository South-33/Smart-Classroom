#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import json

with open("/dev/shm/smartcampus/status.json", encoding="utf-8") as stream:
    payload = json.load(stream)

print(json.dumps({
    slot_id: {"camera": job.get("camera"), "metrics": job.get("metrics")}
    for slot_id, job in (payload.get("jobs") or {}).items()
}, indent=2))
PY
