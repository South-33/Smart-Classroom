#!/usr/bin/env bash
set -euo pipefail

activate=0
if [[ "${1:-}" == "--activate" ]]; then
  activate=1
  shift
fi
if [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--activate]" >&2
  exit 2
fi

# The physical Jetson display is an appliance surface. Ubuntu maintenance is
# still available through apt/SSH and SmartCampus health is available through
# the desktop/CLI, but unrelated desktop applications must never paint over
# the terminal.

uid="$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$uid/bus}"

session_name=smartcampus-terminal
session_launcher=/usr/local/bin/smartcampus-terminal-session
session_desktop=/usr/share/xsessions/${session_name}.desktop
account_path="/org/freedesktop/Accounts/User${uid}"

if ! sudo -n true >/dev/null 2>&1; then
  echo "Passwordless sudo is required to install the appliance display session" >&2
  exit 3
fi

# A retired manual setup forced DP-1 through a synthetic 1920x1080 EDID. The
# physical controller advertises 1024x600 as its preferred timing; driving the
# synthetic 148.5 MHz mode produced physical-only red/blue pixel corruption
# while the X11 capture stayed clean. Remove only those known legacy overrides
# and let NVIDIA validate the real sink EDID on the next Xorg start.
xorg_config=/etc/X11/xorg.conf
if sudo -n test -f "$xorg_config"; then
  sudo -n sed -i \
    -e '/ConnectedMonitor.*DP-1/d' \
    -e '/CustomEDID.*smartcampus-1080p\.bin/d' \
    "$xorg_config"
fi

# Keep the known-good GDM/Xorg/xcb display contract, but remove the GNOME
# desktop, compositor and session helpers that exist only to host one
# fullscreen SmartCampus surface.  The existing systemd service remains the
# single owner of the terminal process and its restart/resource policy.
sudo -n install -m 0755 /dev/stdin "$session_launcher" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cleanup() {
  systemctl --user stop smartcampus-terminal.service >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 0' HUP INT TERM

systemctl --user reset-failed smartcampus-terminal.service >/dev/null 2>&1 || true
systemctl --user restart smartcampus-terminal.service

# GDM needs a long-lived session leader. Keep it independent of terminal
# restarts, but stop the service if this graphical session is intentionally
# torn down or changed through recovery.
while true; do
  /usr/bin/sleep 30 &
  wait $! || true
done
EOF

sudo -n install -m 0644 /dev/stdin "$session_desktop" <<EOF
[Desktop Entry]
Name=SmartCampus Terminal
Comment=Dedicated SmartCampus appliance display session
Exec=$session_launcher
TryExec=$session_launcher
Type=Application
DesktopNames=SmartCampusTerminal
EOF

for property in Session XSession; do
  sudo -n busctl call \
    org.freedesktop.Accounts \
    "$account_path" \
    org.freedesktop.Accounts.User \
    "Set${property}" s "$session_name" >/dev/null
done

autostart_dir="$HOME/.config/autostart"
dbus_service_dir="$HOME/.local/share/dbus-1/services"
mkdir -p "$autostart_dir" "$dbus_service_dir"

# Hide only desktop helpers that can open windows, banners, first-run screens,
# or background UI on this dedicated terminal. Core GNOME display/input/network
# services remain untouched.
for desktop_entry in \
  gnome-initial-setup-copy-worker.desktop \
  gnome-initial-setup-first-login.desktop \
  gnome-software-service.desktop \
  nvl4t-readme.sh \
  nvpmodel_indicator.desktop \
  org.gnome.DejaDup.Monitor.desktop \
  org.gnome.Evolution-alarm-notify.desktop \
  org.gnome.SettingsDaemon.DiskUtilityNotify.desktop \
  org.gnome.SettingsDaemon.PrintNotifications.desktop \
  print-applet.desktop \
  snap-userd-autostart.desktop \
  tracker-miner-fs-3.desktop \
  ubuntu-advantage-notification.desktop \
  ubuntu-report-on-upgrade.desktop \
  update-notifier.desktop; do
  cat >"$autostart_dir/$desktop_entry" <<'EOF'
[Desktop Entry]
Hidden=true
EOF
done

# GNOME Software is session-D-Bus activatable even when its autostart entry is
# hidden. Shadow the two activatable names for this user so another desktop
# helper cannot silently respawn it later. This does not affect apt over SSH.
block_dbus_service() {
  local file_name="$1"
  local service_name="$2"
  cat >"$dbus_service_dir/$file_name" <<EOF
[D-BUS Service]
Name=$service_name
Exec=/bin/false
EOF
}
block_dbus_service org.gnome.Software.service org.gnome.Software
block_dbus_service org.freedesktop.PackageKit.service org.freedesktop.PackageKit

# Stop anything already launched in the current graphical login. The autostart
# and D-Bus rules above keep the next login clean; these make the change take
# effect immediately without rebooting the appliance.
systemctl --user mask --now \
  tracker-miner-fs-3.service \
  org.gnome.SettingsDaemon.PrintNotifications.service >/dev/null 2>&1 || true
# Old indicator launches can leave event-waiting children after the UI exits.
# Stop their application groups as well as hiding the next autostart.
systemctl --user stop 'app-gnome-nvpmodel_indicator-*.scope' >/dev/null 2>&1 || true
pkill -f '^/usr/bin/gnome-software( |$)' 2>/dev/null || true
pkill -x update-notifier 2>/dev/null || true
pkill -f '^/usr/bin/python3 /usr/bin/update-manager( |$)' 2>/dev/null || true
pkill -f '^/usr/libexec/evolution-data-server/evolution-alarm-notify$' 2>/dev/null || true
pkill -x gsd-print-notifications 2>/dev/null || true

# Do not allow generic OS notification banners on the physical terminal. The
# terminal itself still shows SmartCampus state such as pipeline/camera faults.
if command -v gsettings >/dev/null 2>&1; then
  gsettings set org.gnome.desktop.session idle-delay 0
  gsettings set org.gnome.desktop.screensaver lock-enabled false
  gsettings set org.gnome.settings-daemon.plugins.power idle-dim false
  gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing'
  gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-battery-type 'nothing'
  gsettings set com.ubuntu.update-notifier no-show-notifications true >/dev/null 2>&1 || true
  gsettings set org.gnome.software download-updates-notify false >/dev/null 2>&1 || true
  gsettings set org.gnome.desktop.notifications show-banners false >/dev/null 2>&1 || true
  gsettings set org.gnome.desktop.notifications show-in-lock-screen false >/dev/null 2>&1 || true
fi

if [[ "$activate" -eq 1 ]]; then
  # Selection above applies to the next GDM login. Deployment activates it
  # immediately so the exact production session is health-checked before the
  # operation is allowed to pass.
  #
  # Wake the sink before restarting Xorg. If the saved SmartCampus display mode
  # is Off, the previous X server can leave the controller in DPMS sleep. Xorg
  # then sees no EDID and falls back to an 8x8 root. Stop the terminal first so
  # it cannot race this temporary wake; the new terminal restores the saved
  # display policy after Xorg has read the real EDID.
  terminal_settings="$HOME/.config/smartcampus/terminal.env"
  display_output=""
  if [[ -f "$terminal_settings" ]]; then
    # This is the same trusted per-user settings file sourced by the terminal
    # launcher installed by install_services.sh.
    # shellcheck disable=SC1090
    source "$terminal_settings"
    display_output="${SMARTCAMPUS_TERMINAL_OUTPUT:-}"
  fi
  systemctl --user stop smartcampus-terminal.service >/dev/null 2>&1 || true
  DISPLAY=:0 XAUTHORITY="/run/user/$uid/gdm/Xauthority" \
    xset s off +dpms dpms 0 0 0 dpms force on >/dev/null 2>&1 || true
  DISPLAY=:0 XAUTHORITY="/run/user/$uid/gdm/Xauthority" \
    xset -dpms >/dev/null 2>&1 || true
  sudo -n systemctl restart gdm3
  terminal_ready=0
  for _ in $(seq 1 125); do
    output_ready=1
    if [[ -n "$display_output" ]]; then
      output_ready=0
      if DISPLAY=:0 XAUTHORITY="/run/user/$uid/gdm/Xauthority" \
        xrandr --query 2>/dev/null \
        | awk -v output="$display_output" '$1 == output && $2 == "connected" { found=1 } END { exit !found }'; then
        output_ready=1
      fi
    fi
    geometry_ready=0
    if DISPLAY=:0 XAUTHORITY="/run/user/$uid/gdm/Xauthority" \
      xdpyinfo 2>/dev/null \
      | awk '/dimensions:/{split($2, size, "x"); exit !(size[1] > 64 && size[2] > 64)}'; then
      geometry_ready=1
    fi
    if [[ "$output_ready" -eq 1 && "$geometry_ready" -eq 1 ]] \
      && systemctl --user is-active --quiet smartcampus-terminal.service \
      && DISPLAY=:0 XAUTHORITY="/run/user/$uid/gdm/Xauthority" \
        xwininfo -root -tree 2>/dev/null | grep -F 'SmartCampus Terminal' >/dev/null; then
      terminal_ready=1
      break
    fi
    sleep 0.2
  done
  if [[ "$terminal_ready" -ne 1 ]]; then
    echo "SmartCampus physical output/terminal did not return after GDM session activation" >&2
    exit 4
  fi
  if pgrep -x gnome-shell >/dev/null 2>&1; then
    echo "GNOME Shell is still running after SmartCampus session activation" >&2
    exit 5
  fi
fi

echo "SmartCampus terminal session is locked to appliance UI; OS maintenance remains available through SSH."
