set -eu
echo '=== clock ==='
date -Is
uptime
echo '=== service ==='
systemctl --user show smartcampus-desktop.service -p ActiveState -p SubState -p MainPID -p NRestarts -p MemoryCurrent -p MemoryPeak -p CPUUsageNSec 2>/dev/null || true
systemctl --user show smartcampus-desktop.service -p ControlGroup -p MemoryHigh -p MemoryMax -p MemorySwapMax 2>/dev/null || true
pid=$(systemctl --user show smartcampus-desktop.service -p MainPID --value 2>/dev/null || echo 0)
if [ "$pid" != "0" ] && [ -r "/proc/$pid/status" ]; then
  grep -E '^(VmRSS|VmHWM|VmSwap|Threads):' "/proc/$pid/status"
fi
ps -p "$pid" -o pid,lstart,etime,%cpu,%mem,rss,vsz,nlwp,cmd --no-headers 2>/dev/null || true
echo "open_fds=$(find "/proc/$pid/fd" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)"
control_group=$(systemctl --user show smartcampus-desktop.service -p ControlGroup --value 2>/dev/null || true)
if [ -n "$control_group" ] && [ -d "/sys/fs/cgroup$control_group" ]; then
  echo '=== service memory pressure/events ==='
  for name in memory.current memory.peak memory.events memory.pressure memory.stat; do
    path="/sys/fs/cgroup$control_group/$name"
    if [ -r "$path" ]; then
      echo "--- $name"
      if [ "$name" = memory.stat ]; then
        grep -E '^(anon|file|kernel|pagetables|sock|shmem|file_mapped|file_dirty|inactive_anon|active_anon|inactive_file|active_file|workingset_refault_anon|workingset_refault_file) ' "$path"
      else
        cat "$path"
      fi
    fi
  done
fi
echo '=== top resident processes ==='
ps -eo pid,ppid,comm,%cpu,%mem,rss,vsz --sort=-rss | head -15
echo '=== memory ==='
free -h
swapon --show
echo '=== power mode / clocks ==='
sudo -n nvpmodel -q 2>/dev/null || true
sudo -n /usr/local/sbin/smartcampus-jetson-performance status 2>/dev/null || true
systemctl status nvfancontrol --no-pager -l 2>/dev/null | head -20 || true
echo '=== throttle counters ==='
for f in /sys/devices/platform/*gpu*/devfreq/*/cur_freq /sys/kernel/debug/bpmp/debug/soctherm/oc3/stats /sys/devices/platform/tegra-capture-vi/nvhost_vi5/num_channels; do
  [ -r "$f" ] && { echo "--- $f"; cat "$f"; }
done
echo '=== tegrastats sample ==='
timeout 12 tegrastats --interval 1000 2>/dev/null || true
echo '=== recent service warnings/perf ==='
journalctl --user -u smartcampus-desktop.service --since '4 hours ago' --no-pager -o short-iso 2>/dev/null | tail -120 || true
journalctl --user -u smartcampus-desktop.service --since '4 hours ago' --no-pager -o short-iso 2>/dev/null | grep -Ei 'RECENT|AVG|FPS|OOM|memory|restart|OC3|thrott|over.current|error|warning|adaptive|exposure|batch|capture' | tail -160 || true
journalctl --user -u smartcampus-desktop.service --since '2 hours ago' --no-pager -o short-iso 2>/dev/null | grep -Ei 'RECENT|AVG|FPS|OOM|memory|restart|OC3|thrott|over.current|error|warning|adaptive|exposure|batch|capture' | tail -160 || true
echo '=== kernel faults ==='
journalctl -k --since '2 hours ago' --no-pager 2>/dev/null | grep -Ei 'oom|out of memory|thrott|over.current|oc[123]|thermal|xusb|uvc|usb.*reset' | tail -80 || true
