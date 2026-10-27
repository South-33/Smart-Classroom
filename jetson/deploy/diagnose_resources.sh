#!/usr/bin/env bash
set -eu

units=(
  smartcampus-telemetry.service
  smartcampus-engine.service
  smartcampus-recorder.service
  smartcampus-remote.service
  smartcampus-portal.service
  smartcampus-terminal.service
)
if [[ -f "$HOME/.config/smartcampus/portal-tunnel.yml" ]]; then
  units+=(smartcampus-portal-tunnel.service)
fi

echo '=== deep stack/resource diagnostic ==='
echo '=== clock ==='
date -Is
uptime

echo '=== services ==='
for unit in "${units[@]}"; do
  echo "--- ${unit}"
  systemctl --user show "${unit}" \
    -p ActiveState -p SubState -p MainPID -p NRestarts \
    -p MemoryCurrent -p MemoryPeak -p CPUUsageNSec \
    -p ControlGroup -p MemoryHigh -p MemoryMax -p MemorySwapMax
  pid=$(systemctl --user show "${unit}" -p MainPID --value 2>/dev/null || echo 0)
  if [ "$pid" != "0" ] && [ -r "/proc/$pid/status" ]; then
    grep -E '^(VmRSS|VmHWM|VmSwap|Threads):' "/proc/$pid/status"
    ps -p "$pid" -o pid,lstart,etime,%cpu,%mem,rss,vsz,nlwp,cmd --no-headers 2>/dev/null || true
    echo "open_fds=$(find "/proc/$pid/fd" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)"
  fi
done

echo '=== service memory pressure/events ==='
for unit in "${units[@]}"; do
  control_group=$(systemctl --user show "${unit}" -p ControlGroup --value 2>/dev/null || true)
  if [ -n "$control_group" ] && [ -d "/sys/fs/cgroup$control_group" ]; then
    echo "--- ${unit} (${control_group})"
    for name in memory.current memory.peak memory.events memory.pressure memory.stat; do
      path="/sys/fs/cgroup$control_group/$name"
      if [ -r "$path" ]; then
        echo "--- $name"
        if [ "$name" = memory.stat ]; then
          grep -E '^(anon|file|kernel|pagetables|sock|shmem|file_mapped|file_dirty|inactive_anon|active_anon|inactive_file|active_file|workingset_refault_anon|workingset_refault_file) ' "$path" || true
        else
          cat "$path"
        fi
      fi
    done
  fi
done

echo '=== top resident processes ==='
echo '(ps %CPU below is a lifetime average; interval CPU is reported with tegrastats below)'
ps -eo pid,ppid,comm,%cpu,%mem,rss,vsz --sort=-rss | head -20
echo '=== memory ==='
free -h
swapon --show

echo '=== power mode / clocks ==='
sudo -n nvpmodel -q 2>/dev/null || true
sudo -n /usr/local/sbin/smartcampus-jetson-performance status 2>/dev/null || true
systemctl status nvfancontrol --no-pager -l 2>/dev/null | head -20 || true

echo '=== throttle counters ==='
for path in /sys/devices/platform/*gpu*/devfreq/*/cur_freq /sys/kernel/debug/bpmp/debug/soctherm/oc3/stats /sys/devices/platform/tegra-capture-vi/nvhost_vi5/num_channels; do
  [ -r "$path" ] && { echo "--- $path"; cat "$path"; }
done

echo '=== tegrastats sample ==='
cpu_probe_output=$(mktemp /tmp/smartcampus-process-cpu.XXXXXX)
cpu_probe_pid=""
if [ -x .venv/bin/python ] && [ -f jetson/benchmark/process_cpu_probe.py ]; then
  .venv/bin/python jetson/benchmark/process_cpu_probe.py --seconds 10 \
    >"$cpu_probe_output" 2>&1 &
  cpu_probe_pid=$!
fi
timeout 12 tegrastats --interval 1000 2>/dev/null || true
if [ -n "$cpu_probe_pid" ]; then
  wait "$cpu_probe_pid" || true
  echo '=== interval process CPU/RSS ==='
  cat "$cpu_probe_output"
fi
rm -f "$cpu_probe_output"

echo '=== current IPC/status ==='
if [ -x .venv/bin/python ]; then
  .venv/bin/python - <<'PY' || true
import json
from pipeline.preview.ipc import default_ipc_dir

path = default_ipc_dir() / "status.json"
if not path.exists():
    print("status.json: missing")
else:
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({
        "state": payload.get("state"),
        "error": payload.get("error"),
        "streams": payload.get("streams"),
        "resources": payload.get("resources"),
    }, indent=2, sort_keys=True))
PY
fi

echo '=== recent service warnings/perf ==='
journalctl --user \
  -u smartcampus-telemetry.service \
  -u smartcampus-engine.service \
  -u smartcampus-recorder.service \
  -u smartcampus-remote.service \
  -u smartcampus-terminal.service \
  --since '4 hours ago' --no-pager -o short-iso | tail -240 || true

echo '=== kernel faults ==='
journalctl -k --since '2 hours ago' --no-pager 2>/dev/null \
  | grep -Ei 'oom|out of memory|thrott|over.current|oc[123]|thermal|xusb|uvc|usb.*reset' \
  | tail -100 || true
