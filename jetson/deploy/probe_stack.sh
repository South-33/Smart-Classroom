#!/usr/bin/env bash
set -u
started_seconds=$SECONDS

units=(
  smartcampus-telemetry.service
  smartcampus-engine.service
  smartcampus-recorder.service
  smartcampus-media.service
  smartcampus-remote.service
  smartcampus-shared.service
  smartcampus-terminal.service
)
service_failures=0
production_failures=0
telemetry_failures=0
shared_failures=0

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
  printf '%-42s state=%-9s pid=%-7s restarts=%-3s memory=%-8s exit=%s\n' \
    "$unit" "$state" "$pid" "$restarts" "$memory_display" "$exit_status"
  if [[ "$state" != active ]]; then
    service_failures=$((service_failures + 1))
  fi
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
printf 'shared dashboard port: '
shared_socket=$(ss -ltnH '( sport = :8766 )' 2>/dev/null || true)
if [[ "$shared_socket" == *"127.0.0.1:8766"* ]]; then
  echo 'loopback-only'
else
  echo 'missing or not loopback-only'
  shared_failures=1
fi
python - <<'PY'
import json
from urllib.request import urlopen

try:
    with urlopen("http://127.0.0.1:8766/api/v1/bootstrap", timeout=2.0) as response:
        payload = json.load(response)
except Exception as exc:
    print(f"shared dashboard API: unavailable ({type(exc).__name__})")
    raise SystemExit(1)
if payload.get("profile") != "shared":
    raise SystemExit("shared dashboard returned the wrong authority profile")
print("shared dashboard API: reachable")
PY
if [[ "$?" -ne 0 ]]; then
  shared_failures=1
fi
echo '--- IPC ---'
ls -lh /dev/shm/smartcampus 2>/dev/null || true
python jetson/deploy/check_production_runtime.py --summary
if [[ "$?" -ne 0 ]]; then
  production_failures=1
fi
echo '--- processes (ps %cpu is lifetime average; use jetson diagnose for interval CPU) ---'
ps -eo pid,rss,%cpu,cmd --sort=-rss | grep -E 'pipeline.runtime.run|pipeline.recording.recorder|ui.dashboard.server.media|ui.dashboard.server.server|ui.terminal.app' | grep -v grep || true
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
pipeline = payload.get("pipeline") or {}
face_gallery = pipeline.get("face_gallery") or {}
passage_worker = pipeline.get("passage_worker") or {}
print(json.dumps({
    "path": str(path),
    "size_bytes": stat.st_size,
    "age_seconds": round(age_seconds, 1),
    "recorded_at_utc": payload.get("recorded_at_utc"),
    "availability": (payload.get("status") or {}).get("availability"),
    "engine_pid": (payload.get("engine") or {}).get("pid"),
    "engine_state": (payload.get("engine") or {}).get("state"),
    "combined_fps_2s": pipeline.get("combined_processed_fps_2s"),
    "batch_cycle_max_ms_30s": pipeline.get("batch_cycle_max_ms_30s"),
    "publication_max_ms_30s": pipeline.get("publication_max_ms_30s"),
    "passage_dropped_batches": passage_worker.get("dropped_batches"),
    "gallery_captured": face_gallery.get("captured"),
    "gallery_skipped_pad": face_gallery.get("skipped_pad"),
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

echo '--- recording continuity (24h) ---'
python - <<'PY'
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

path = Path.home() / ".local/state/smartcampus/recorder/continuity.jsonl"
if not path.is_file():
    print("continuity: not initialized yet")
else:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    recent = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            ts = datetime.fromisoformat(str(rec.get("recorded_at_utc") or "").replace("Z", "+00:00"))
        except (ValueError, TypeError):
            continue
        if ts >= cutoff:
            recent.append(rec)
    counts = Counter(str(r.get("severity") or "unknown") for r in recent)
    print(json.dumps({
        "events_24h": len(recent),
        "by_severity": dict(counts),
        "latest": recent[-3:],
    }, indent=2))
PY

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

if (( service_failures != 0 || production_failures != 0 || telemetry_failures != 0 || shared_failures != 0 )); then
  echo '--- recent failure logs ---'
  print_recent_logs smartcampus-telemetry.service 15
  print_recent_logs smartcampus-engine.service 35
  print_recent_logs smartcampus-recorder.service 20
  print_recent_logs smartcampus-media.service 20
  print_recent_logs smartcampus-remote.service 20
  print_recent_logs smartcampus-shared.service 20
  print_recent_logs smartcampus-terminal.service 15
fi
echo '--- summary ---'
if (( service_failures == 0 && production_failures == 0 && telemetry_failures == 0 && shared_failures == 0 )); then
  echo 'health: PASS (core services active, engine running, private operator and localhost shared dashboards available, telemetry and recorder current)'
else
  echo "health: FAIL (inactive_services=$service_failures, production_not_ready=$production_failures, telemetry_not_ready=$telemetry_failures, shared_not_ready=$shared_failures)"
fi
echo "probe_duration_seconds=$((SECONDS - started_seconds))"
exit "$([[ $service_failures -eq 0 && $production_failures -eq 0 && $telemetry_failures -eq 0 && $shared_failures -eq 0 ]] && echo 0 || echo 1)"
