set -eu
date -Is
systemctl --user show smartcampus-desktop.service -p ActiveState -p SubState -p MainPID -p NRestarts -p MemoryCurrent -p CPUUsageNSec
pid=$(systemctl --user show smartcampus-desktop.service -p MainPID --value)
grep -E '^(VmRSS|VmHWM|VmSwap|Threads):' "/proc/$pid/status"
echo "open_fds=$(find "/proc/$pid/fd" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)"
control_group=$(systemctl --user show smartcampus-desktop.service -p ControlGroup --value)
for name in memory.current memory.events memory.pressure; do
  echo "--- $name"
  path="/sys/fs/cgroup$control_group/$name"
  [ ! -r "$path" ] || cat "$path"
done
free -h
sudo -n /usr/local/sbin/smartcampus-jetson-performance status
echo '=== camera/kernel events after warmup ==='
journalctl -k --since '2026-07-21 13:54:00' --no-pager | grep -Ei 'uvc|usb.*reset|oom|out of memory|thrott|over.current|oc[123]|thermal' || true
