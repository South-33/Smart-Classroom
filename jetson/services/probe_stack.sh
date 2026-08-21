#!/usr/bin/env bash
set -u
started_seconds=$SECONDS

units=(
  smartcampus-telemetry.service
  smartcampus-engine.service
  smartcampus-recorder.service
  smartcampus-remote.service
  smartcampus-terminal.service
)
optional_units=(
  smartcampus-desktop-display.service
  smartcampus-desktop-ui.service
)
service_failures=0
status_failures=0
telemetry_failures=0
recorder_failures=0

echo '--- units ---'
for unit in "${units[@]}"; do
  state=$(systemctl --user is-active "$unit" 2>/dev/null || true)
  pid=$(systemctl --user show "$unit" -p MainPID --value 2>/dev/null || true)
  restarts=$(systemctl --user show "$unit" -p NRestarts --value 2>/dev/null || true)
  exit_status=$(systemctl --user show "$unit" -p ExecMainStatus --value 2>/dev/null || true)
  memory=$(systemctl --user show "$unit" -p MemoryCurrent --value 2>/dev/null || true)
  [[ -n "$state" ]] || state=unknown
  [[ -n "$pid" ]] || pid=0
  [[ -n "$restarts" ]] || restarts=?
  [[ -n "$exit_status" ]] || exit_status=?
  memory_display=n/a
  if [[ "$memory" =~ ^[0-9]+$ ]] && (( memory > 0 )); then
    memory_display=$(awk -v bytes="$memory" 'BEGIN {printf "%.0fMiB", bytes / 1048576}')
  fi
  printf '%-42s state=%-9s pid=%-7s restarts=%-3s rss=%-8s exit=%s\n' \
    "$unit" "$state" "$pid" "$restarts" "$memory_display" "$exit_status"
  if [[ "$state" != active ]]; then
    service_failures=$((service_failures + 1))
  fi
done
for unit in "${optional_units[@]}"; do
  state=$(systemctl --user is-active "$unit" 2>/dev/null || true)
  pid=$(systemctl --user show "$unit" -p MainPID --value 2>/dev/null || true)
  [[ -n "$state" ]] || state=unknown
  [[ -n "$pid" ]] || pid=0
  printf '%-42s state=%-9s pid=%-7s (fallback)\n' "$unit" "$state" "$pid"
done
echo '--- remote access ---'
if command -v tailscale >/dev/null 2>&1; then
  tailscale status --json 2>/dev/null | python -c '
import json, sys
payload = json.load(sys.stdin)
print("tailscale: " + str(payload.get("BackendState")) + " " + ", ".join(payload.get("Self", {}).get("TailscaleIPs", [])))
' || echo 'tailscale: unavailable'
  printf 'tailscale SSH: '
  tailscale debug prefs 2>/dev/null | grep -E '"RunSSH"' | head -n 1 || true
else
  echo 'tailscale: not installed'
fi
printf 'OpenSSH: '
systemctl is-active ssh 2>/dev/null || systemctl is-active sshd 2>/dev/null || true
printf 'remote bridge port: '
ss -ltn '( sport = :8765 )' 2>/dev/null | tail -n +2 | grep -q . && echo listening || echo unavailable
printf 'fallback desktop VNC port: '
ss -ltn '( sport = :5901 )' 2>/dev/null | tail -n +2 | grep -q . && echo listening || echo stopped
echo '--- IPC ---'
ls -lh /dev/shm/smartcampus 2>/dev/null || true
python - <<'PY'
from smartcampus.runtime.preview_ipc import read_status
import json
import sys
status = read_status(max_age_seconds=5)
if status is None:
    print('status: unavailable/stale')
    raise SystemExit(1)
else:
    state = status.get('state')
    health = status.get('health') or {}
    adaface_runtime = health.get('adaface_runtime')
    yolo_runtime = health.get('yolo_runtime')
    board_power_w = health.get('board_power_w')
    cpu_temp_c = health.get('cpu_temp_c')
    gpu_temp_c = health.get('gpu_temp_c')
    recording_source_error = health.get('recording_source_error')
    print(json.dumps({
        'state': state,
        'adaface_runtime': adaface_runtime,
        'yolo_runtime': yolo_runtime,
        'board_power_w': board_power_w,
        'cpu_temp_c': cpu_temp_c,
        'gpu_temp_c': gpu_temp_c,
        'recording_source_error': recording_source_error,
        'age_seconds': round(status.get('age_seconds', 0), 2),
        'error': status.get('error'),
        'streams': {
            slot: {
                'camera': (item.get('camera') or {}).get('name'),
                'preview_frame_index': item.get('preview_frame_index'),
                'recording_frame_index': item.get('recording_frame_index'),
                'capture_fps': ((item.get('capture_health') or {}).get('capture') or {}).get('current_2s'),
                'processed_fps': (item.get('processed') or {}).get('current_2s'),
                'frame_index': item.get('frame_index'),
                'track_count': len(item.get('tracks') or []),
            }
            for slot, item in (status.get('streams') or {}).items()
        },
    }, indent=2))
    if state != 'running':
        print(f"status: not ready (state={state!r})")
        raise SystemExit(1)
    if not str(adaface_runtime or '').startswith('tensorrt-fp16/'):
        print(f"status: AdaFace acceleration inactive (runtime={adaface_runtime!r})")
        raise SystemExit(1)
    if yolo_runtime != 'tensorrt':
        print(f"status: YOLO acceleration inactive (runtime={yolo_runtime!r})")
        raise SystemExit(1)
    if recording_source_error:
        print(f"status: recording source publisher failed ({recording_source_error})")
        raise SystemExit(1)
    if isinstance(board_power_w, (int, float)) and board_power_w > 25.0:
        print(f"status: board power exceeds qualification limit ({board_power_w:.3f} W)")
        raise SystemExit(1)
    temperatures = [
        float(value)
        for value in (cpu_temp_c, gpu_temp_c)
        if isinstance(value, (int, float))
    ]
    if temperatures and max(temperatures) >= 70.0:
        print(f"status: temperature exceeds qualification limit ({max(temperatures):.1f} C)")
        raise SystemExit(1)
PY
if [[ "$?" -ne 0 ]]; then
  status_failures=1
fi
echo '--- processes ---'
ps -eo pid,rss,%cpu,cmd --sort=-rss | grep -E 'smartcampus.runtime.run|automatic_recording|remote_server|ui.terminal.app|ui.desktop.app|Xvfb :1|x11vnc -display :1|xfce4-session' | grep -v grep || true
echo '--- memory ---'
free -h

echo '--- telemetry ---'
python - <<'PY'
from pathlib import Path
import json
import time

path = Path.home() / ".local/state/smartcampus/telemetry/engine-health.jsonl"
try:
    stat = path.stat()
    lines = path.read_text(encoding="utf-8").splitlines()
    payload = json.loads(lines[-1])
except (FileNotFoundError, OSError, ValueError, IndexError, TypeError) as exc:
    print(f"telemetry: unavailable ({type(exc).__name__})")
    raise SystemExit(1)
age_seconds = max(0.0, time.time() - stat.st_mtime)
print(json.dumps({
    "path": str(path),
    "size_bytes": stat.st_size,
    "age_seconds": round(age_seconds, 1),
    "recorded_at_utc": payload.get("recorded_at_utc"),
    "availability": (payload.get("status") or {}).get("availability"),
    "engine_pid": (payload.get("engine") or {}).get("pid"),
    "engine_state": (payload.get("engine") or {}).get("state"),
}, indent=2))
if (
    payload.get("record_type") != "engine_health"
    or age_seconds > 30.0
    or (payload.get("status") or {}).get("availability") != "fresh"
    or (payload.get("engine") or {}).get("state") != "running"
):
    raise SystemExit(1)
PY
if [[ "$?" -ne 0 ]]; then
  telemetry_failures=1
fi

print_recent_logs() {
  local unit="$1"
  local lines="$2"
  local logs
  logs=$(journalctl --user -u "$unit" --no-pager -n "$lines" -o short-iso 2>/dev/null || true)
  if [[ -n "$logs" ]]; then
    printf '%s\n' "$logs"
  else
    echo '(no entries)'
  fi
}

echo '--- recent telemetry log ---'
print_recent_logs smartcampus-telemetry.service 15
echo '--- recent engine log ---'
print_recent_logs smartcampus-engine.service 35
echo '--- recent recorder log ---'
print_recent_logs smartcampus-recorder.service 20
echo '--- recorder state ---'
python - <<'PY'
from pathlib import Path
import json
import time

path = Path.home() / ".local/state/smartcampus/recorder/status.json"
try:
    stat = path.stat()
    payload = json.loads(path.read_text(encoding="utf-8"))
except (FileNotFoundError, OSError, ValueError, TypeError) as exc:
    print(f"recorder: unavailable ({type(exc).__name__})")
    raise SystemExit(1)
else:
    age_seconds = max(0.0, time.time() - stat.st_mtime)
    mode = str(payload.get("mode") or "")
    source_age_seconds = payload.get("source_age_seconds")
    session_age_seconds = float(payload.get("session_age_seconds") or 0.0)
    print(json.dumps({
        "mode": mode,
        "effective_fps": payload.get("effective_fps"),
        "health_allowed": payload.get("health_allowed"),
        "health_reasons": payload.get("health_reasons"),
        "writer_drops": payload.get("writer_drops"),
        "source_age_seconds": source_age_seconds,
        "source_frame_sizes": payload.get("source_frame_sizes"),
        "last_error": payload.get("last_error"),
        "root": payload.get("root"),
        "age_seconds": round(age_seconds, 1),
    }, indent=2))
    if age_seconds > 10.0 or mode not in {"background", "event", "suspended", "disabled"}:
        raise SystemExit(1)
    if (
        mode in {"background", "event"}
        and session_age_seconds > 5.0
        and (not isinstance(source_age_seconds, (int, float)) or source_age_seconds > 3.0)
    ):
        raise SystemExit(1)
PY
if [[ "$?" -ne 0 ]]; then
  recorder_failures=1
fi
echo '--- recent remote bridge log ---'
print_recent_logs smartcampus-remote.service 20
echo '--- recent terminal log ---'
print_recent_logs smartcampus-terminal.service 15
echo '--- recent desktop-display log ---'
print_recent_logs smartcampus-desktop-display.service 15
echo '--- recent desktop UI log ---'
print_recent_logs smartcampus-desktop-ui.service 20
echo '--- summary ---'
if (( service_failures == 0 && status_failures == 0 && telemetry_failures == 0 && recorder_failures == 0 )); then
  echo 'health: PASS (core services active, engine running, remote bridge available, telemetry and recorder current)'
else
  echo "health: FAIL (inactive_services=$service_failures, status_not_ready=$status_failures, telemetry_not_ready=$telemetry_failures, recorder_not_ready=$recorder_failures)"
fi
echo "probe_duration_seconds=$((SECONDS - started_seconds))"
exit "$([[ $service_failures -eq 0 && $status_failures -eq 0 && $telemetry_failures -eq 0 && $recorder_failures -eq 0 ]] && echo 0 || echo 1)"
