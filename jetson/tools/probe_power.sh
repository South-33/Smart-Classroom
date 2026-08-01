#!/usr/bin/env bash
set -u
echo '--- nvpmodel ---'
sudo -n /usr/sbin/nvpmodel -q 2>&1 || true
echo '--- fan ---'
grep -E 'FAN_DEFAULT_PROFILE|FAN_PROFILE' /etc/nvfancontrol.conf 2>/dev/null | head -20 || true
systemctl is-active nvfancontrol.service 2>/dev/null || true
echo '--- OC counters ---'
for path in /sys/class/hwmon/hwmon*/oc*_event_cnt; do
  [[ -f "$path" ]] && printf '%s=%s\n' "$path" "$(cat "$path")"
done
echo '--- clock lease state ---'
sudo -n /usr/local/sbin/smartcampus-jetson-performance status 2>&1 || true
echo '--- tegrastats ---'
# R36 tegrastats has no --count option; timeout bounds the sample instead.
timeout 4 tegrastats --interval 1000 2>&1 || true
echo '--- recent OC log lines ---'
journalctl --user -u smartcampus-engine.service --since '-10 min' --no-pager 2>&1 | grep -Ei 'OC3|over-current|overcurrent|clock lease|GPU profile' | tail -30 || true
