#!/usr/bin/env bash
set -euo pipefail

restart_clients=1
case "${1:-}" in
  "") ;;
  --engine-only) restart_clients=0 ;;
  *) echo "Usage: $0 [--engine-only]" >&2; exit 2 ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python="$repo_root/.venv/bin/python"
bin_dir="$HOME/.local/bin"
unit_dir="$HOME/.config/systemd/user"
settings_dir="$HOME/.config/smartcampus"

if [[ ! -x "$python" ]]; then
  echo "SmartCampus virtual environment is missing: $python" >&2
  exit 2
fi
for command in Xvfb x11vnc xfwm4 dbus-run-session xdpyinfo; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Required terminal/desktop UI command is missing: $command" >&2
    exit 3
  fi
done

mkdir -p "$bin_dir" "$unit_dir" "$settings_dir"

# This Jetson is a dedicated SmartCampus appliance, not a general GNOME
# workstation. Keep the graphical session used by the physical terminal and keep
# manual apt/update capability, but do not auto-start desktop/background
# services that consume unified memory, CPU, or swap while hidden behind it.
autostart_dir="$HOME/.config/autostart"
mkdir -p "$autostart_dir"
for desktop_entry in \
  gnome-software-service.desktop \
  tracker-miner-fs-3.desktop \
  org.gnome.Evolution-alarm-notify.desktop; do
  cat >"$autostart_dir/$desktop_entry" <<'EOF'
[Desktop Entry]
Hidden=true
EOF
done
systemctl --user disable --now tracker-miner-fs-3.service >/dev/null 2>&1 || true
pkill -f '^/usr/bin/gnome-software --gapplication-service$' 2>/dev/null || true
pkill -f '^/usr/libexec/evolution-data-server/evolution-alarm-notify$' 2>/dev/null || true

# Qualified on the dedicated 8 GiB Orin Nano appliance on 2026-08-18. None of
# these services had an active SmartCampus role (no Docker containers,
# Bluetooth devices, modem, or printer/discovery dependency). Stopping them
# recovered unified-memory headroom without changing terminal UI, SSH/Tailscale,
# camera throughput, or the validated Jetson clock state. Keep NetworkManager,
# ssh, tailscaled, GDM/Xorg, and the SmartCampus units untouched here.
if sudo -n true >/dev/null 2>&1; then
  sudo -n systemctl disable --now \
    docker.service docker.socket containerd.service \
    bluetooth.service ModemManager.service \
    avahi-daemon.service avahi-daemon.socket \
    power-profiles-daemon.service >/dev/null 2>&1 || true
  sudo -n systemctl mask --now packagekit.service fwupd.service >/dev/null 2>&1 || true
  # Keep the root-owned clock/power helper in lockstep with the synced source.
  # This also refreshes its narrow sudoers rule, which is required by recorded
  # power-mode experiments without granting the engine arbitrary root access.
  sudo -n bash "$repo_root/jetson/deploy/install_performance_profile.sh" "$(id -un)"
else
  echo "WARNING: passwordless sudo unavailable; system service trim and the Jetson performance helper were not refreshed" >&2
fi

if [[ ! -f "$repo_root/config.json" ]]; then
  echo "Tracked production config is missing: $repo_root/config.json" >&2
  exit 4
fi

cat >"$bin_dir/smartcampus-telemetry" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
exec $(printf '%q' "$python") jetson/services/record_engine_health.py
EOF

cat >"$bin_dir/smartcampus-engine" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/pipeline/src:$repo_root")
exec $(printf '%q' "$python") -m smartcampus.runtime.run --config config.json
EOF

cat >"$bin_dir/smartcampus-recorder" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/pipeline/src:$repo_root")
settings="\$HOME/.config/smartcampus/recorder.env"
if [[ -f "\$settings" ]]; then
  set -a
  source "\$settings"
  set +a
fi
exec $(printf '%q' "$python") -m smartcampus.runtime.automatic_recording
EOF

cat >"$bin_dir/smartcampus-remote" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/pipeline/src:$repo_root")
settings="\$HOME/.config/smartcampus/remote.env"
if [[ -f "\$settings" ]]; then
  set -a
  source "\$settings"
  set +a
fi
exec $(printf '%q' "$python") -m smartcampus.runtime.remote_server \\
  --host "\${SMARTCAMPUS_REMOTE_HOST:-tailscale}" \\
  --port "\${SMARTCAMPUS_REMOTE_PORT:-8765}" \\
  --preview-fps "\${SMARTCAMPUS_REMOTE_PREVIEW_FPS:-30}" \\
  --jpeg-quality "\${SMARTCAMPUS_REMOTE_JPEG_QUALITY:-72}"
EOF

cat >"$bin_dir/smartcampus-terminal" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/pipeline/src:$repo_root")
settings="\$HOME/.config/smartcampus/terminal.env"
[[ ! -f "\$settings" ]] || source "\$settings"
output="\${SMARTCAMPUS_TERMINAL_OUTPUT:-}"
output_rotation="\${SMARTCAMPUS_TERMINAL_OUTPUT_ROTATION:-normal}"
if [[ -n "\$output" ]]; then
  /usr/bin/xrandr --output "\$output" --rotate "\$output_rotation"
fi
exec $(printf '%q' "$python") -m ui.terminal.app \\
  --width "\${SMARTCAMPUS_TERMINAL_WIDTH:-600}" \\
  --height "\${SMARTCAMPUS_TERMINAL_HEIGHT:-1024}" \\
  --refresh-fps "\${SMARTCAMPUS_TERMINAL_REFRESH_FPS:-30}"
EOF

cat >"$bin_dir/smartcampus-desktop-display" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
display=:1
cleanup() {
  trap - EXIT INT TERM
  jobs -pr | xargs -r kill 2>/dev/null || true
  wait || true
}
trap cleanup EXIT INT TERM
unset SESSION_MANAGER DBUS_SESSION_BUS_ADDRESS WAYLAND_DISPLAY
/usr/bin/Xvfb "$display" -screen 0 1920x1080x24 -nolisten tcp -noreset &
for _attempt in $(seq 1 50); do
  if DISPLAY="$display" /usr/bin/xdpyinfo >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done
if ! DISPLAY="$display" /usr/bin/xdpyinfo >/dev/null 2>&1; then
  echo "Virtual desktop display $display did not become ready" >&2
  exit 4
fi
# The desktop UI is a single full-screen application. A panel, desktop-icons
# process, power plugin, notification plugin, and audio panel only consume RAM
# and wakeups on this headless VNC display. Keep just a lightweight window
# manager so the Qt app remains movable/resizable when connected remotely.
DISPLAY="$display" /usr/bin/dbus-run-session -- /bin/bash -c '
  set -e
  exec /usr/bin/xfwm4 --replace
' &
/usr/bin/x11vnc -display "$display" -localhost -rfbport 5901 -forever -shared -repeat -noxdamage -nopw -wait 100 -defer 50 &
wait -n
echo "A virtual desktop display component exited unexpectedly" >&2
exit 5
EOF

cat >"$bin_dir/smartcampus-desktop-ui" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/pipeline/src:$repo_root")
for _attempt in \$(seq 1 50); do
  if DISPLAY=:1 /usr/bin/xdpyinfo >/dev/null 2>&1; then
    exec $(printf '%q' "$python") -m ui.desktop.app
  fi
  sleep 0.1
done
echo 'Virtual desktop display :1 is unavailable' >&2
exit 4
EOF

chmod 0755 \
  "$bin_dir/smartcampus-telemetry" \
  "$bin_dir/smartcampus-engine" \
  "$bin_dir/smartcampus-recorder" \
  "$bin_dir/smartcampus-remote" \
  "$bin_dir/smartcampus-terminal" \
  "$bin_dir/smartcampus-desktop-display" \
  "$bin_dir/smartcampus-desktop-ui"

if [[ ! -f "$settings_dir/recorder.env" ]]; then
  cat >"$settings_dir/recorder.env" <<'EOF'
# Leave SMARTCAMPUS_RECORDING_ROOT empty to use /mnt/smartcampus-recordings
# automatically when it is a real mounted filesystem, otherwise use the repo's
# output/automatic_recordings directory.
SMARTCAMPUS_RECORDING_ROOT=
SMARTCAMPUS_RECORDING_ENABLED=1
SMARTCAMPUS_RECORDING_BACKGROUND_FPS=2
SMARTCAMPUS_RECORDING_EVENT_FPS=15
SMARTCAMPUS_RECORDING_DEGRADED_EVENT_FPS=5
SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=300
SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=60
SMARTCAMPUS_RECORDING_POST_ROLL_SECONDS=10
SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=1800
SMARTCAMPUS_RECORDING_BACKGROUND_GIB=16
SMARTCAMPUS_RECORDING_CONTEXT_GIB=16
SMARTCAMPUS_RECORDING_EVENT_GIB=48
SMARTCAMPUS_RECORDING_MIN_FREE_GIB=48
EOF
fi
# Migrate only the old shipped defaults; preserve deliberate local overrides.
sed -i \
  -e 's/^SMARTCAMPUS_RECORDING_EVENT_FPS=10$/SMARTCAMPUS_RECORDING_EVENT_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_EVENT_FPS=20$/SMARTCAMPUS_RECORDING_EVENT_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_EVENT_FPS=16$/SMARTCAMPUS_RECORDING_EVENT_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=30$/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=300/' \
  -e 's/^SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=300$/SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=1800/' \
  "$settings_dir/recorder.env"
if ! grep -q '^SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=' "$settings_dir/recorder.env"; then
  printf '%s\n' 'SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=60' >>"$settings_dir/recorder.env"
fi

if [[ ! -f "$settings_dir/remote.env" ]]; then
  cat >"$settings_dir/remote.env" <<'EOF'
# Bind only to the Jetson's Tailscale IPv4 address by default. The traffic is
# carried inside Tailscale; set a token as an additional application-level gate
# when the tailnet contains devices that should not operate SmartCampus.
SMARTCAMPUS_REMOTE_HOST=tailscale
SMARTCAMPUS_REMOTE_PORT=8765
SMARTCAMPUS_REMOTE_PREVIEW_FPS=30
SMARTCAMPUS_REMOTE_JPEG_QUALITY=72
SMARTCAMPUS_REMOTE_TOKEN=
EOF
fi
sed -i \
  -e 's/^SMARTCAMPUS_REMOTE_PREVIEW_FPS=18$/SMARTCAMPUS_REMOTE_PREVIEW_FPS=30/' \
  "$settings_dir/remote.env"

if [[ ! -f "$settings_dir/terminal.env" && -f "$settings_dir/kiosk.env" ]]; then
  sed 's/^SMARTCAMPUS_KIOSK_/SMARTCAMPUS_TERMINAL_/' \
    "$settings_dir/kiosk.env" >"$settings_dir/terminal.env"
fi
rm -f "$settings_dir/kiosk.env"

if [[ ! -f "$settings_dir/terminal.env" ]]; then
  cat >"$settings_dir/terminal.env" <<'EOF'
# Logical application canvas. With xrandr output rotation=right, a 1024x600
# panel normally becomes a 600x1024 logical screen.
SMARTCAMPUS_TERMINAL_WIDTH=600
SMARTCAMPUS_TERMINAL_HEIGHT=1024
SMARTCAMPUS_TERMINAL_REFRESH_FPS=30
# Set these after `xrandr --query` confirms the physical LCD output name.
SMARTCAMPUS_TERMINAL_OUTPUT=
SMARTCAMPUS_TERMINAL_OUTPUT_ROTATION=normal
EOF
fi
sed -i \
  -e 's/^SMARTCAMPUS_TERMINAL_REFRESH_FPS=24$/SMARTCAMPUS_TERMINAL_REFRESH_FPS=30/' \
  "$settings_dir/terminal.env"

cat >"$unit_dir/smartcampus-telemetry.service" <<EOF
[Unit]
Description=SmartCampus bounded engine health telemetry
Before=smartcampus-engine.service
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-telemetry
Restart=always
RestartSec=5
TimeoutStopSec=5
MemoryHigh=64M
MemoryMax=96M
Nice=15
CPUWeight=1
IOWeight=1
UMask=0077
NoNewPrivileges=true
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-engine.service" <<EOF
[Unit]
Description=SmartCampus standalone camera and AI engine
After=default.target network-online.target smartcampus-telemetry.service
Wants=network-online.target smartcampus-telemetry.service
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-engine
ExecStopPost=-/usr/bin/sudo -n /usr/local/sbin/smartcampus-jetson-performance restore --all
Restart=on-failure
RestartSec=5
TimeoutStopSec=25
OOMPolicy=stop
MemoryHigh=6000M
MemoryMax=6500M
CPUWeight=1000
Environment=PYTHONUNBUFFERED=1
Environment=SMARTCAMPUS_JETSON_PERFORMANCE=1
Environment=SMARTCAMPUS_JETSON_GPU_PROFILE=turbo
Environment=MALLOC_ARENA_MAX=2
Environment=PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.80,max_split_size_mb:128

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-recorder.service" <<EOF
[Unit]
Description=SmartCampus low-priority automatic event recorder
After=smartcampus-engine.service
Wants=smartcampus-engine.service
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-recorder
Restart=always
RestartSec=5
TimeoutStopSec=10
MemoryHigh=256M
MemoryMax=320M
MemorySwapMax=0
TasksMax=32
CPUQuota=50%
CPUWeight=1
IOWeight=1
Nice=19
CPUSchedulingPolicy=idle
IOSchedulingClass=idle
OOMScoreAdjust=900
Environment=PYTHONUNBUFFERED=1
Environment=MALLOC_ARENA_MAX=2

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-remote.service" <<EOF
[Unit]
Description=SmartCampus Tailscale UI bridge
After=network-online.target smartcampus-engine.service
Wants=network-online.target smartcampus-engine.service
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-remote
Restart=always
RestartSec=3
TimeoutStopSec=5
MemoryHigh=192M
MemoryMax=256M
CPUQuota=100%
CPUWeight=2
IOWeight=1
Nice=15
OOMScoreAdjust=700
Environment=PYTHONUNBUFFERED=1
Environment=MALLOC_ARENA_MAX=2

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-terminal.service" <<EOF
[Unit]
Description=SmartCampus physical terminal UI
After=graphical-session.target smartcampus-engine.service
Wants=smartcampus-engine.service
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-terminal
Restart=always
RestartSec=2
TimeoutStopSec=5
MemoryHigh=256M
MemoryMax=384M
Nice=10
CPUWeight=10
Environment=DISPLAY=:0
Environment=XAUTHORITY=/run/user/%U/gdm/Xauthority
Environment=QT_QPA_PLATFORM=xcb
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=graphical-session.target
EOF

cat >"$unit_dir/smartcampus-desktop-display.service" <<EOF
[Unit]
Description=SmartCampus independent 1920x1080 TigerVNC-compatible desktop display
After=default.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-desktop-display
Restart=on-failure
RestartSec=3
TimeoutStopSec=10
KillMode=control-group
MemoryHigh=256M
MemoryMax=384M
Nice=10
CPUWeight=10

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-desktop-ui.service" <<EOF
[Unit]
Description=SmartCampus detached desktop UI
After=smartcampus-desktop-display.service smartcampus-engine.service
Requires=smartcampus-desktop-display.service
Wants=smartcampus-engine.service

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-desktop-ui
Restart=always
RestartSec=3
TimeoutStopSec=10
MemoryHigh=384M
MemoryMax=512M
Nice=10
CPUWeight=10
Environment=DISPLAY=:1
Environment=QT_QPA_PLATFORM=xcb
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

# Retire pre-reorganization UI unit/binary names after the new files are in place.
systemctl --user disable --now \
  smartcampus-kiosk.service \
  smartcampus-operator-display.service \
  smartcampus-operator.service \
  smartcampus-desktop.service 2>/dev/null || true
rm -f \
  "$unit_dir/smartcampus-kiosk.service" \
  "$unit_dir/smartcampus-operator-display.service" \
  "$unit_dir/smartcampus-operator.service" \
  "$unit_dir/smartcampus-desktop.service" \
  "$bin_dir/smartcampus-kiosk" \
  "$bin_dir/smartcampus-operator-display" \
  "$bin_dir/smartcampus-operator" \
  "$bin_dir/smartcampus-desktop"
systemctl --user daemon-reload
# The VNC desktop remains installed for fallback/debugging, but it is no longer
# part of the always-on appliance. Start it on demand with `dev.ps1 jetson vnc`.
systemctl --user disable --now \
  smartcampus-desktop-ui.service \
  smartcampus-desktop-display.service 2>/dev/null || true
systemctl --user reset-failed \
  smartcampus-desktop-ui.service \
  smartcampus-desktop-display.service 2>/dev/null || true
systemctl --user enable \
  smartcampus-telemetry.service \
  smartcampus-engine.service \
  smartcampus-recorder.service \
  smartcampus-remote.service \
  smartcampus-terminal.service
systemctl --user restart smartcampus-telemetry.service
systemctl --user restart smartcampus-engine.service
systemctl --user restart smartcampus-recorder.service
systemctl --user restart smartcampus-remote.service
if [[ "$restart_clients" -eq 1 ]]; then
  systemctl --user restart smartcampus-terminal.service
fi

echo "Installed the detached SmartCampus stack."
echo "Telemetry: systemctl --user status smartcampus-telemetry.service"
echo "Engine:    systemctl --user status smartcampus-engine.service"
echo "Recorder:  systemctl --user status smartcampus-recorder.service"
echo "Remote:    systemctl --user status smartcampus-remote.service"
echo "Terminal:  systemctl --user status smartcampus-terminal.service"
echo "Desktop:   fallback only; systemctl --user start smartcampus-desktop-ui.service"
echo "VNC:       fallback only; use .\\dev.ps1 jetson vnc from Windows"
