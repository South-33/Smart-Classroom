#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv_python="$repo_root/.venv/bin/python"
wrapper="$HOME/.local/bin/smartcampus-desktop"
service_dir="$HOME/.config/systemd/user"
service_path="$service_dir/smartcampus-desktop.service"

if [[ ! -x "$venv_python" ]]; then
  echo "SmartCampus virtual environment is missing: $venv_python" >&2
  exit 2
fi

mkdir -p "$(dirname "$wrapper")" "$service_dir"

cat >"$wrapper" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
exec $(printf '%q' "$venv_python") -m smartcampus.desktop --terminal
EOF
chmod 0755 "$wrapper"

cat >"$service_path" <<EOF
[Unit]
Description=SmartCampus physical-display desktop
After=graphical-session.target
PartOf=graphical-session.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$wrapper
ExecStopPost=-/usr/bin/sudo -n /usr/local/sbin/smartcampus-jetson-performance restore --all
Restart=on-failure
RestartSec=5
TimeoutStopSec=20
OOMPolicy=stop
# Keep enough RAM for GNOME, camera drivers, SSH recovery, and systemd. The
# application normally stays below the high watermark; a native allocator
# regression is contained to this restartable service instead of invoking the
# machine-wide OOM killer.
MemoryHigh=6G
MemoryMax=6656M
Environment=DISPLAY=:0
Environment=QT_QPA_PLATFORM=xcb
Environment=PYTHONUNBUFFERED=1
Environment=SMARTCAMPUS_JETSON_PERFORMANCE=1

[Install]
WantedBy=graphical-session.target
EOF

systemctl --user daemon-reload
systemctl --user enable smartcampus-desktop.service
systemctl --user restart smartcampus-desktop.service
echo "Installed and started $service_path"
echo "Inspect: systemctl --user status smartcampus-desktop.service"
echo "Logs:   journalctl --user -u smartcampus-desktop.service -f"
