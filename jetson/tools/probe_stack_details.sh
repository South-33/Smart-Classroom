#!/usr/bin/env bash
set -u
for unit in smartcampus-telemetry.service smartcampus-engine.service smartcampus-kiosk.service smartcampus-operator-display.service smartcampus-operator.service; do
  echo "--- $unit ---"
  systemctl --user --no-pager --full status "$unit" 2>&1 | head -45 || true
done
echo '--- engine children ---'
pstree -ap "$(systemctl --user show -p MainPID --value smartcampus-engine.service)" 2>/dev/null || true
echo '--- camera owners ---'
fuser -v /dev/video0 /dev/video2 2>&1 || true
echo '--- display 0 ---'
DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority xrandr --current 2>&1 | head -45 || true
