#!/usr/bin/env bash
set -euo pipefail

restart_clients=1
restart_services=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --engine-only) restart_clients=0 ;;
    --defer-restarts) restart_services=0 ;;
    *) echo "Usage: $0 [--engine-only] [--defer-restarts]" >&2; exit 2 ;;
  esac
  shift
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python="$repo_root/.venv/bin/python"
bin_dir="$HOME/.local/bin"
unit_dir="$HOME/.config/systemd/user"
settings_dir="$HOME/.config/smartcampus"

if [[ ! -x "$python" ]]; then
  echo "SmartCampus virtual environment is missing: $python" >&2
  exit 2
fi

mkdir -p "$bin_dir" "$unit_dir" "$settings_dir"

# This Jetson is a dedicated SmartCampus appliance, not a general GNOME
# workstation. Lock the graphical login to appliance behavior before installing
# services so package/software helpers cannot appear over the terminal.
bash "$repo_root/jetson/deploy/configure_terminal_session.sh"

# Qualified on the dedicated 8 GiB Orin Nano appliance on 2026-08-18. None of
# these services had an active SmartCampus role (no Docker containers,
# Bluetooth devices, modem, or printer/discovery dependency). Stopping them
# recovered unified-memory headroom without changing terminal UI, SSH/Tailscale,
# camera throughput, or the validated Jetson clock state. Keep NetworkManager,
# ssh, tailscaled, GDM/Xorg, and the SmartCampus units untouched here.
if sudo -n true >/dev/null 2>&1; then
  # Keep failure evidence across a power cycle without unbounded disk or RAM logs.
  sudo -n mkdir -p /etc/systemd/journald.conf.d
  sudo -n install -m 0644 /dev/stdin /etc/systemd/journald.conf.d/70-smartcampus.conf <<'JOURNAL'
[Journal]
Storage=persistent
SystemMaxUse=128M
RuntimeMaxUse=32M
MaxRetentionSec=7day
SyncIntervalSec=30s
JOURNAL
  sudo -n systemd-tmpfiles --create --prefix /var/log/journal
  sudo -n systemctl restart systemd-journald
  sudo -n journalctl --flush
  sudo -n systemctl disable --now \
    docker.service docker.socket containerd.service \
    bluetooth.service ModemManager.service \
    avahi-daemon.service avahi-daemon.socket \
    power-profiles-daemon.service >/dev/null 2>&1 || true
  # PackageKit is permanently blocked so it cannot take the apt/dpkg lock behind
  # the appliance. Keep fwupd merely disabled: NVIDIA's signed JetPack
  # bootloader OTA invokes it on demand during explicit maintenance.
  sudo -n systemctl mask --now packagekit.service >/dev/null 2>&1 || true
  sudo -n systemctl unmask fwupd.service >/dev/null 2>&1 || true
  sudo -n systemctl disable --now fwupd.service >/dev/null 2>&1 || true
  # Keep the root-owned clock/power helper in lockstep with the synced source.
  # This also refreshes its narrow sudoers rule, which is required by recorded
  # power-mode experiments without granting the engine arbitrary root access.
  sudo -n bash "$repo_root/jetson/deploy/install_performance_profile.sh" "$(id -un)"
  # This fixed appliance must not proactively bounce between classroom APs.
  # Realtek flags: bit 0 = expired-link recovery, bit 1 = resume, bit 2 = active roam.
  # Preserve recovery; apply once when NetworkManager brings the interface up.
  sudo -n install -m 0755 /dev/stdin /etc/NetworkManager/dispatcher.d/70-smartcampus-wifi <<'WIFI'
#!/bin/sh
[ "$2" = up ] || exit 0
flags="/proc/net/rtl88x2ce/$1/roam_flags"
[ -w "$flags" ] || exit 0
read -r value < "$flags"
printf '%x\n' "$((value & ~4))" > "$flags"
WIFI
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
  --preview-fps "\${SMARTCAMPUS_REMOTE_PREVIEW_FPS:-15}" \\
  --jpeg-quality "\${SMARTCAMPUS_REMOTE_JPEG_QUALITY:-72}" \\
  --tuya-env-file "\${SMARTCAMPUS_TUYA_ENV_FILE:-\$HOME/.config/smartcampus/tuya.env}"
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
exec $(printf '%q' "$python") -m ui.dashboard.terminal.app \\
  --width "\${SMARTCAMPUS_TERMINAL_WIDTH:-600}" \\
  --height "\${SMARTCAMPUS_TERMINAL_HEIGHT:-1024}" \\
  --refresh-fps "\${SMARTCAMPUS_TERMINAL_REFRESH_FPS:-30}"
EOF

chmod 0755 \
  "$bin_dir/smartcampus-telemetry" \
  "$bin_dir/smartcampus-engine" \
  "$bin_dir/smartcampus-recorder" \
  "$bin_dir/smartcampus-remote" \
  "$bin_dir/smartcampus-terminal"

if [[ ! -f "$settings_dir/recorder.env" ]]; then
  cat >"$settings_dir/recorder.env" <<'EOF'
SMARTCAMPUS_RECORDING_ENABLED=1
SMARTCAMPUS_RECORDING_BACKGROUND_FPS=2
SMARTCAMPUS_RECORDING_EVENT_FPS=15
SMARTCAMPUS_RECORDING_DEGRADED_EVENT_FPS=5
SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=30
SMARTCAMPUS_RECORDING_PRE_ROLL_CHUNKS=2
SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=60
SMARTCAMPUS_RECORDING_POST_ROLL_SECONDS=10
SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=1800
SMARTCAMPUS_RECORDING_RESERVE_GIB=24
EOF
fi
# Migrate only the old shipped defaults; preserve deliberate local overrides.
sed -i \
  -e 's/^SMARTCAMPUS_RECORDING_EVENT_FPS=10$/SMARTCAMPUS_RECORDING_EVENT_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_EVENT_FPS=20$/SMARTCAMPUS_RECORDING_EVENT_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_EVENT_FPS=16$/SMARTCAMPUS_RECORDING_EVENT_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=300$/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=30/' \
  -e 's/^SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=300$/SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS=1800/' \
  -e '/^SMARTCAMPUS_RECORDING_ROOT=/d' \
  -e '/^SMARTCAMPUS_RECORDING_BACKGROUND_GIB=/d' \
  -e '/^SMARTCAMPUS_RECORDING_CONTEXT_GIB=/d' \
  -e '/^SMARTCAMPUS_RECORDING_EVENT_GIB=/d' \
  -e '/^SMARTCAMPUS_RECORDING_MIN_FREE_GIB=/d' \
  "$settings_dir/recorder.env"
if ! grep -q '^SMARTCAMPUS_RECORDING_RESERVE_GIB=' "$settings_dir/recorder.env"; then
  printf '%s\n' 'SMARTCAMPUS_RECORDING_RESERVE_GIB=24' >>"$settings_dir/recorder.env"
fi
if ! grep -q '^SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=' "$settings_dir/recorder.env"; then
  printf '%s\n' 'SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS=60' >>"$settings_dir/recorder.env"
fi
if ! grep -q '^SMARTCAMPUS_RECORDING_PRE_ROLL_CHUNKS=' "$settings_dir/recorder.env"; then
  printf '%s\n' 'SMARTCAMPUS_RECORDING_PRE_ROLL_CHUNKS=2' >>"$settings_dir/recorder.env"
fi

if [[ ! -f "$settings_dir/remote.env" ]]; then
  cat >"$settings_dir/remote.env" <<'EOF'
# Bind only to the Jetson's Tailscale IPv4 address by default. The traffic is
# carried inside Tailscale; set a token as an additional application-level gate
# when the tailnet contains devices that should not operate SmartCampus.
SMARTCAMPUS_REMOTE_HOST=tailscale
SMARTCAMPUS_REMOTE_PORT=8765
SMARTCAMPUS_REMOTE_PREVIEW_FPS=15
SMARTCAMPUS_REMOTE_JPEG_QUALITY=72
SMARTCAMPUS_REMOTE_TOKEN=
SMARTCAMPUS_TUYA_ENV_FILE=
EOF
fi
# Preserve deliberate preview-rate overrides, including 30 FPS diagnostics.

if [[ ! -f "$settings_dir/terminal.env" ]]; then
  cat >"$settings_dir/terminal.env" <<'EOF'
# Windowed fallback canvas. Fullscreen terminal mode derives its canvas from
# the active rotated X11 screen, so this does not need to match the panel mode.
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
After=network-online.target smartcampus-telemetry.service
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
Environment=SMARTCAMPUS_JETSON_CPU_MAX_KHZ=1497600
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

systemctl --user daemon-reload
systemctl --user enable \
  smartcampus-telemetry.service \
  smartcampus-engine.service \
  smartcampus-recorder.service \
  smartcampus-remote.service \
  smartcampus-terminal.service
if [[ "$restart_services" -eq 1 ]]; then
  systemctl --user restart smartcampus-telemetry.service
  systemctl --user restart smartcampus-engine.service
  systemctl --user restart smartcampus-recorder.service
  systemctl --user restart smartcampus-remote.service
  if [[ "$restart_clients" -eq 1 ]]; then
    systemctl --user restart smartcampus-terminal.service
  fi
else
  echo "Installed service launchers; service restarts deferred by caller."
fi

echo "Installed the detached SmartCampus stack."
echo "Telemetry: systemctl --user status smartcampus-telemetry.service"
echo "Engine:    systemctl --user status smartcampus-engine.service"
echo "Recorder:  systemctl --user status smartcampus-recorder.service"
echo "Remote:    systemctl --user status smartcampus-remote.service"
echo "Terminal:  systemctl --user status smartcampus-terminal.service"
