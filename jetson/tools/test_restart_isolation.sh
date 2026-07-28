#!/usr/bin/env bash
set -euo pipefail

engine_pid="$(systemctl --user show -p MainPID --value smartcampus-engine.service)"
before_index="$(python - <<'PY'
from smartcampus.preview_ipc import read_status
s = read_status(max_age_seconds=3) or {}
print(((s.get('jobs') or {}).get('A') or {}).get('preview_frame_index', -1))
PY
)"
echo "engine pid=$engine_pid frame=$before_index"

systemctl --user restart smartcampus-kiosk.service
sleep 2
[[ "$(systemctl --user show -p MainPID --value smartcampus-engine.service)" == "$engine_pid" ]]
systemctl --user is-active --quiet smartcampus-kiosk.service

systemctl --user restart smartcampus-operator.service
sleep 4
[[ "$(systemctl --user show -p MainPID --value smartcampus-engine.service)" == "$engine_pid" ]]
systemctl --user is-active --quiet smartcampus-operator.service

systemctl --user restart smartcampus-operator-display.service
sleep 6
[[ "$(systemctl --user show -p MainPID --value smartcampus-engine.service)" == "$engine_pid" ]]
systemctl --user is-active --quiet smartcampus-operator-display.service
if ! systemctl --user is-active --quiet smartcampus-operator.service; then
  systemctl --user restart smartcampus-operator.service
  sleep 4
fi
systemctl --user is-active --quiet smartcampus-operator.service

after_index="$(python - <<'PY'
from smartcampus.preview_ipc import read_status
s = read_status(max_age_seconds=3) or {}
print(((s.get('jobs') or {}).get('A') or {}).get('preview_frame_index', -1))
PY
)"
if ((after_index <= before_index)); then
  echo "Engine frame index did not advance across client restarts: $before_index -> $after_index" >&2
  exit 5
fi
echo "PASS: clients restarted independently; engine pid=$engine_pid frame=$before_index->$after_index"
