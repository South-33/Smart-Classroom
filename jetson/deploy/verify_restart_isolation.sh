#!/usr/bin/env bash
set -euo pipefail

units=(
  smartcampus-telemetry.service
  smartcampus-engine.service
  smartcampus-recorder.service
  smartcampus-media.service
  smartcampus-remote.service
  smartcampus-shared.service
  smartcampus-terminal.service
)

for unit in "${units[@]}"; do
  if ! systemctl --user is-active --quiet "$unit"; then
    echo "Restart-isolation qualification requires an active stack; $unit is not active" >&2
    exit 20
  fi
done

ensure_stack_active() {
  systemctl --user start "${units[@]}" >/dev/null 2>&1 || true
}
trap ensure_stack_active EXIT

service_pid() {
  systemctl --user show "$1" -p MainPID --value
}

wait_engine_ready() {
  local deadline=$((SECONDS + 120))
  local state=waiting
  while (( SECONDS < deadline )); do
    state=$(python - <<'PY'
from pipeline.preview.ipc import read_status

status = read_status(max_age_seconds=3) or {}
streams = status.get("streams") or {}
ready = status.get("state") == "running" and all(
    int((streams.get(slot) or {}).get("preview_frame_index", -1)) >= 0
    for slot in ("A", "B")
)
print("ready" if ready else "waiting")
PY
)
    if [[ "$state" == ready ]]; then
      return 0
    fi
    if ! systemctl --user is-active --quiet smartcampus-engine.service; then
      echo "Engine stopped while waiting for readiness" >&2
      return 1
    fi
    sleep 1
  done
  echo "Engine readiness timed out" >&2
  return 1
}

frame_total() {
  python - <<'PY'
from pipeline.preview.ipc import read_status

status = read_status(max_age_seconds=3) or {}
streams = status.get("streams") or {}
print(sum(int((streams.get(slot) or {}).get("frame_index", -1)) for slot in ("A", "B")))
PY
}

engine_before=$(service_pid smartcampus-engine.service)
recorder_before=$(service_pid smartcampus-recorder.service)
media_before=$(service_pid smartcampus-media.service)
remote_before=$(service_pid smartcampus-remote.service)
shared_before=$(service_pid smartcampus-shared.service)
terminal_before=$(service_pid smartcampus-terminal.service)

systemctl --user restart smartcampus-engine.service
wait_engine_ready
engine_after=$(service_pid smartcampus-engine.service)
[[ "$engine_after" != 0 && "$engine_after" != "$engine_before" ]]
[[ "$(service_pid smartcampus-recorder.service)" == "$recorder_before" ]]
[[ "$(service_pid smartcampus-media.service)" == "$media_before" ]]
[[ "$(service_pid smartcampus-remote.service)" == "$remote_before" ]]
[[ "$(service_pid smartcampus-shared.service)" == "$shared_before" ]]
[[ "$(service_pid smartcampus-terminal.service)" == "$terminal_before" ]]
echo "PASS: engine restarted $engine_before->$engine_after without restarting clients"

frame_before=$(frame_total)
for unit in \
  smartcampus-media.service \
  smartcampus-remote.service \
  smartcampus-shared.service \
  smartcampus-terminal.service; do
  media_pid_before=$(service_pid smartcampus-media.service)
  remote_pid_before=$(service_pid smartcampus-remote.service)
  shared_pid_before=$(service_pid smartcampus-shared.service)
  systemctl --user restart "$unit"
  sleep 3
  systemctl --user is-active --quiet "$unit"
  [[ "$(service_pid smartcampus-engine.service)" == "$engine_after" ]]
  [[ "$(service_pid smartcampus-recorder.service)" == "$recorder_before" ]]
  if [[ "$unit" != smartcampus-media.service ]]; then
    [[ "$(service_pid smartcampus-media.service)" == "$media_pid_before" ]]
  fi
  if [[ "$unit" != smartcampus-remote.service ]]; then
    [[ "$(service_pid smartcampus-remote.service)" == "$remote_pid_before" ]]
  fi
  if [[ "$unit" != smartcampus-shared.service ]]; then
    [[ "$(service_pid smartcampus-shared.service)" == "$shared_pid_before" ]]
  fi
  wait_engine_ready
  echo "PASS: $unit restarted without restarting the engine"
done

frame_after=$(frame_total)
if (( frame_after <= frame_before )); then
  echo "Engine frames did not advance across client restarts: $frame_before -> $frame_after" >&2
  exit 21
fi

trap - EXIT
echo "PASS: restart isolation qualified; engine frames $frame_before->$frame_after"
