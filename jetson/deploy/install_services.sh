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

# The recorder's MPEG-4 Q3 path is qualified against the static FFmpeg shipped
# by imageio-ffmpeg 0.6.0. Fail service installation instead of silently using
# a different system encoder on the production Jetson.
"$python" - <<'PY'
from pathlib import Path
import imageio_ffmpeg

if imageio_ffmpeg.__version__ != "0.6.0":
    raise SystemExit(
        f"SmartCampus recorder requires imageio-ffmpeg 0.6.0, found {imageio_ffmpeg.__version__}"
    )
version = imageio_ffmpeg.get_ffmpeg_version()
if version != "7.0.2-static":
    raise SystemExit(f"SmartCampus recorder requires FFmpeg 7.0.2-static, found {version}")
executable = Path(imageio_ffmpeg.get_ffmpeg_exe())
if not executable.is_file():
    raise SystemExit(f"Qualified recorder FFmpeg is missing: {executable}")
print(f"Recorder FFmpeg: {version} ({executable})")
PY

mkdir -p "$bin_dir" "$unit_dir" "$settings_dir"

# The qualified JetPack user manager delegates only the memory and pids cgroup
# controllers. systemd accepts CPUQuota/CPUWeight/IOWeight in user units, but
# no cpu.max/cpu.weight/io.weight files exist for these services, so those
# settings are inert and misleading. Use the process scheduler controls below
# for real contention policy; keep memory/pids limits in the delegated cgroup.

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
ForwardToSyslog=no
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
    rsyslog.service \
    power-profiles-daemon.service \
    snapd.service snapd.socket snapd.seeded.service snapd.snap-repair.timer \
    nvargus-daemon.service nvweston.service \
    kerneloops.service switcheroo-control.service \
    apt-daily.timer apt-daily-upgrade.timer \
    update-notifier-download.timer motd-news.timer >/dev/null 2>&1 || true
  # PackageKit is permanently blocked so it cannot take the apt/dpkg lock behind
  # the appliance. Keep fwupd merely disabled: NVIDIA's signed JetPack
  # bootloader OTA invokes it on demand during explicit maintenance.
  sudo -n systemctl mask --now packagekit.service >/dev/null 2>&1 || true
  sudo -n systemctl unmask fwupd.service >/dev/null 2>&1 || true
  sudo -n systemctl disable --now fwupd.service fwupd-refresh.timer >/dev/null 2>&1 || true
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
  # Keep the two fixed USB cameras out of USB autosuspend so the xHCI controller
  # does not power-cycle or reset them mid-capture (uvcvideo -71 / ENODEV).
  sudo -n install -m 0644 /dev/stdin /etc/udev/rules.d/70-smartcampus-cameras.rules <<'UDEV'
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="04b4", ATTR{idProduct}=="0497", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="32e4", ATTR{idProduct}=="0298", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"
UDEV
  sudo -n udevadm control --reload-rules >/dev/null 2>&1 || true
  sudo -n udevadm trigger --subsystem-match=usb --attr-match=idVendor=04b4 >/dev/null 2>&1 || true
  sudo -n udevadm trigger --subsystem-match=usb --attr-match=idVendor=32e4 >/dev/null 2>&1 || true
else
  echo "WARNING: passwordless sudo unavailable; system service trim and the Jetson performance helper were not refreshed" >&2
fi

if [[ ! -f "$repo_root/pipeline/runtime/config.json" ]]; then
  echo "Tracked production config is missing: $repo_root/pipeline/runtime/config.json" >&2
  exit 4
fi

cat >"$bin_dir/smartcampus-telemetry" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
exec $(printf '%q' "$python") jetson/deploy/record_engine_health.py
EOF

cat >"$bin_dir/smartcampus-engine" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/.:$repo_root")
exec $(printf '%q' "$python") -m pipeline.runtime.run --config pipeline/runtime/config.json
EOF

cat >"$bin_dir/smartcampus-recorder" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/.:$repo_root")
exec $(printf '%q' "$python") -m pipeline.recording.recorder
EOF

cat >"$bin_dir/smartcampus-media" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/.:$repo_root")
exec $(printf '%q' "$python") -m ui.dashboard.server.media
EOF

cat >"$bin_dir/smartcampus-remote" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/.:$repo_root")
settings="\$HOME/.config/smartcampus/remote.env"
if [[ -f "\$settings" ]]; then
  set -a
  source "\$settings"
  set +a
fi
exec $(printf '%q' "$python") -m ui.dashboard.server.server \\
  --profile operator \\
  --host "\${SMARTCAMPUS_REMOTE_HOST:-tailscale}" \\
  --port "\${SMARTCAMPUS_REMOTE_PORT:-8765}" \\
  --tuya-env-file "\${SMARTCAMPUS_TUYA_ENV_FILE:-\$HOME/.config/smartcampus/tuya.env}"
EOF

cat >"$bin_dir/smartcampus-shared" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/.:$repo_root")
exec $(printf '%q' "$python") -m ui.dashboard.server.server \\
  --profile shared \\
  --host 127.0.0.1 \\
  --port 8766
EOF

cat >"$bin_dir/smartcampus-share" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/.:$repo_root")
exec $(printf '%q' "$python") -m ui.dashboard.server.shared_access "\$@"
EOF

cat >"$bin_dir/smartcampus-terminal" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd $(printf '%q' "$repo_root")
export PYTHONPATH=$(printf '%q' "$repo_root/.:$repo_root")
settings="\$HOME/.config/smartcampus/terminal.env"
[[ ! -f "\$settings" ]] || source "\$settings"
output="\${SMARTCAMPUS_TERMINAL_OUTPUT:-}"
output_rotation="\${SMARTCAMPUS_TERMINAL_OUTPUT_ROTATION:-normal}"
if [[ -n "\$output" ]]; then
  # Xorg can start with the sink detected but no active mode after a GDM
  # restart from DPMS sleep. Explicitly enable the EDID-preferred mode before
  # rotating so the real 1024x600 controller becomes a 600x1024 portrait root.
  /usr/bin/xrandr --output "\$output" --auto --rotate "\$output_rotation"
fi
exec $(printf '%q' "$python") -m ui.terminal.app \\
  --width "\${SMARTCAMPUS_TERMINAL_WIDTH:-600}" \\
  --height "\${SMARTCAMPUS_TERMINAL_HEIGHT:-1024}" \\
  --refresh-fps "\${SMARTCAMPUS_TERMINAL_REFRESH_FPS:-30}"
EOF

chmod 0755 \
  "$bin_dir/smartcampus-telemetry" \
  "$bin_dir/smartcampus-engine" \
  "$bin_dir/smartcampus-recorder" \
  "$bin_dir/smartcampus-media" \
  "$bin_dir/smartcampus-remote" \
  "$bin_dir/smartcampus-shared" \
  "$bin_dir/smartcampus-share" \
  "$bin_dir/smartcampus-terminal"

# Recording policy lives in pipeline/runtime/config.json.

if [[ ! -f "$settings_dir/remote.env" ]]; then
  cat >"$settings_dir/remote.env" <<'EOF'
# Bind only to the Jetson's Tailscale IPv4 address by default. The traffic is
# carried inside Tailscale; set a token as an additional application-level gate
# when the tailnet contains devices that should not operate SmartCampus.
SMARTCAMPUS_REMOTE_HOST=tailscale
SMARTCAMPUS_REMOTE_PORT=8765
SMARTCAMPUS_REMOTE_TOKEN=
SMARTCAMPUS_TUYA_ENV_FILE=
EOF
fi
# Preview behavior comes from the selected production config.
sed -i \
  -e '/^SMARTCAMPUS_REMOTE_PREVIEW_FPS=/d' \
  -e '/^SMARTCAMPUS_REMOTE_JPEG_QUALITY=/d' \
  "$settings_dir/remote.env"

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
UMask=0077
NoNewPrivileges=true
Environment=PYTHONUNBUFFERED=1
UnsetEnvironment=DISPLAY XAUTHORITY WAYLAND_DISPLAY QT_QPA_PLATFORM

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
Restart=always
RestartSec=5
TimeoutStopSec=25
OOMPolicy=stop
MemoryHigh=6000M
MemoryMax=6500M
Environment=PYTHONUNBUFFERED=1
UnsetEnvironment=DISPLAY XAUTHORITY WAYLAND_DISPLAY QT_QPA_PLATFORM
Environment=SMARTCAMPUS_JETSON_PERFORMANCE=1
Environment=SMARTCAMPUS_JETSON_GPU_PROFILE=boosted
Environment=SMARTCAMPUS_JETSON_CPU_MAX_KHZ=1728000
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
KillMode=mixed
TimeoutStopSec=25
MemoryHigh=576M
MemoryMax=640M
MemorySwapMax=0
# FFmpeg has control threads in addition to its single codec thread; allow
# old/new paired encoders to overlap without exhausting the service task budget.
TasksMax=64
Nice=19
CPUSchedulingPolicy=idle
IOSchedulingClass=idle
OOMScoreAdjust=900
Environment=PYTHONUNBUFFERED=1
Environment=MALLOC_ARENA_MAX=2
UnsetEnvironment=DISPLAY XAUTHORITY WAYLAND_DISPLAY QT_QPA_PLATFORM

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-media.service" <<EOF
[Unit]
Description=SmartCampus shared preview media owner
After=smartcampus-engine.service
Wants=smartcampus-engine.service
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-media
Restart=always
RestartSec=3
TimeoutStopSec=5
MemoryHigh=192M
MemoryMax=256M
Nice=15
OOMScoreAdjust=800
UMask=0077
Environment=DISPLAY=:0
Environment=XAUTHORITY=/run/user/%U/gdm/Xauthority
Environment=PYTHONUNBUFFERED=1
Environment=MALLOC_ARENA_MAX=2

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-remote.service" <<EOF
[Unit]
Description=SmartCampus private operator dashboard
After=network-online.target smartcampus-engine.service smartcampus-media.service
Wants=network-online.target smartcampus-engine.service smartcampus-media.service
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-remote
Restart=always
RestartSec=3
TimeoutStopSec=5
MemoryHigh=256M
MemoryMax=320M
Nice=15
OOMScoreAdjust=700
UMask=0077
Environment=PYTHONUNBUFFERED=1
Environment=MALLOC_ARENA_MAX=2
UnsetEnvironment=DISPLAY XAUTHORITY WAYLAND_DISPLAY QT_QPA_PLATFORM

[Install]
WantedBy=default.target
EOF

cat >"$unit_dir/smartcampus-shared.service" <<EOF
[Unit]
Description=SmartCampus localhost shared dashboard
After=network-online.target smartcampus-engine.service smartcampus-media.service smartcampus-recorder.service
Wants=smartcampus-engine.service smartcampus-media.service smartcampus-recorder.service
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=$bin_dir/smartcampus-shared
Restart=always
RestartSec=3
TimeoutStopSec=5
MemoryHigh=192M
MemoryMax=256M
TasksMax=32
Nice=15
OOMScoreAdjust=950
UMask=0077
NoNewPrivileges=true
Environment=PYTHONUNBUFFERED=1
Environment=MALLOC_ARENA_MAX=2
UnsetEnvironment=DISPLAY XAUTHORITY WAYLAND_DISPLAY QT_QPA_PLATFORM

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
Environment=DISPLAY=:0
Environment=XAUTHORITY=/run/user/%U/gdm/Xauthority
Environment=QT_QPA_PLATFORM=xcb
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=graphical-session.target
EOF

# Runtime `systemctl set-property` experiments live outside the tracked unit
# files under user.control and otherwise survive daemon-reload for this login.
# A deployment is a convergence point: discard SmartCampus-only runtime
# overrides so the active services match the units generated above exactly.
runtime_control_dir="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/systemd/user.control"
for dropin_dir in "$runtime_control_dir"/smartcampus-*.service.d; do
  [[ ! -d "$dropin_dir" ]] || rm -rf -- "$dropin_dir"
done

systemctl --user daemon-reload
systemctl --user enable \
  smartcampus-telemetry.service \
  smartcampus-engine.service \
  smartcampus-recorder.service \
  smartcampus-media.service \
  smartcampus-remote.service \
  smartcampus-shared.service \
  smartcampus-terminal.service
if [[ "$restart_services" -eq 1 ]]; then
  systemctl --user restart smartcampus-telemetry.service
  systemctl --user restart smartcampus-engine.service
  systemctl --user restart smartcampus-recorder.service
  systemctl --user restart smartcampus-media.service
  systemctl --user restart smartcampus-remote.service
  systemctl --user restart smartcampus-shared.service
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
echo "Media:     systemctl --user status smartcampus-media.service"
echo "Operator:  systemctl --user status smartcampus-remote.service"
echo "Shared:    systemctl --user status smartcampus-shared.service"
echo "Terminal:  systemctl --user status smartcampus-terminal.service"
