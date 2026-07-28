#!/usr/bin/env bash
set -u
echo '--- VNC packages ---'
dpkg-query -W -f='${binary:Package} ${Version}\n' '*vnc*' 2>/dev/null | grep -Ei 'tiger|vnc' || true
echo '--- user unit files ---'
systemctl --user list-unit-files --no-pager | grep -Ei 'vnc|smartcampus' || true
echo '--- system unit files ---'
systemctl list-unit-files --no-pager | grep -Ei 'vnc|smartcampus' || true
echo '--- service contents ---'
for unit in jetson-screen-vnc.service jetson-screen-novnc.service; do
  echo "[$unit]"
  systemctl cat "$unit" 2>/dev/null || true
done
echo '--- display processes ---'
pgrep -af 'Xorg|Xtigervnc|Xvnc|x11vnc|wayvnc|gnome-remote' || true
echo '--- virtual display tools ---'
command -v Xvfb || true
command -v dbus-run-session || true
command -v gnome-session || true
command -v startxfce4 || true
command -v openbox-session || true
command -v fluxbox || true
echo '--- monitor wrapper ---'
sed -n '1,220p' /home/jetsonnum/bin/start-monitor-vnc 2>/dev/null || true
