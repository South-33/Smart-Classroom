#!/usr/bin/env bash
set -euo pipefail

old_engine="$(systemctl --user show -p MainPID --value smartcampus-engine.service)"
kiosk_pid="$(systemctl --user show -p MainPID --value smartcampus-kiosk.service)"
operator_pid="$(systemctl --user show -p MainPID --value smartcampus-operator.service)"
systemctl --user restart smartcampus-engine.service

deadline=$((SECONDS + 90))
while ((SECONDS < deadline)); do
  state="$(python - <<'PY'
from smartcampus.preview_ipc import read_status
s = read_status(max_age_seconds=3) or {}
jobs = s.get('jobs') or {}
ready = s.get('state') == 'running' and all(
    (jobs.get(slot) or {}).get('preview_frame_index', -1) >= 0
    for slot in ('A', 'B')
)
print('ready' if ready else 'waiting')
PY
)"
  [[ "$state" != ready ]] || break
  sleep 1
done

new_engine="$(systemctl --user show -p MainPID --value smartcampus-engine.service)"
[[ "$new_engine" != 0 && "$new_engine" != "$old_engine" ]]
[[ "$(systemctl --user show -p MainPID --value smartcampus-kiosk.service)" == "$kiosk_pid" ]]
[[ "$(systemctl --user show -p MainPID --value smartcampus-operator.service)" == "$operator_pid" ]]
[[ "$state" == ready ]]
echo "PASS: engine restarted $old_engine->$new_engine and both clients reattached without restarting"
