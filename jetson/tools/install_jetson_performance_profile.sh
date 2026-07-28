#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run with sudo: sudo bash jetson/tools/install_jetson_performance_profile.sh" >&2
  exit 1
fi

target_user="${1:-${SUDO_USER:-}}"
if [[ -z "${target_user}" || "${target_user}" == "root" ]]; then
  echo "Pass the desktop user name when SUDO_USER is unavailable." >&2
  exit 1
fi
if ! id "${target_user}" >/dev/null 2>&1; then
  echo "Unknown user: ${target_user}" >&2
  exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source_helper="${repo_root}/jetson/tools/jetson_performance_profile.py"
target_helper="/usr/local/sbin/smartcampus-jetson-performance"
sudoers_target="/etc/sudoers.d/smartcampus-performance"
sudoers_temp="$(mktemp)"
fan_config="/etc/nvfancontrol.conf"
fan_config_backup="/etc/nvfancontrol.conf.smartcampus-original"
trap 'rm -f "${sudoers_temp}"' EXIT

install -o root -g root -m 0755 "${source_helper}" "${target_helper}"
printf '%s ALL=(root) NOPASSWD: %s *\n' "${target_user}" "${target_helper}" > "${sudoers_temp}"
chmod 0440 "${sudoers_temp}"
visudo -cf "${sudoers_temp}"
install -o root -g root -m 0440 "${sudoers_temp}" "${sudoers_target}"

if [[ -f "${fan_config}" ]] && grep -q 'FAN_DEFAULT_PROFILE quiet' "${fan_config}"; then
  if [[ ! -e "${fan_config_backup}" ]]; then
    cp "${fan_config}" "${fan_config_backup}"
  fi
  sed -i 's/FAN_DEFAULT_PROFILE quiet/FAN_DEFAULT_PROFILE cool/' "${fan_config}"
  if systemctl list-unit-files nvfancontrol.service --no-legend >/dev/null 2>&1; then
    systemctl stop nvfancontrol.service
    rm -f /var/lib/nvfancontrol/status
    systemctl start nvfancontrol.service
  fi
fi

echo "Installed ${target_helper} for ${target_user}."
echo "SmartCampus Desktop can now activate the balanced GPU+EMC lease, boost on person activity, and restore it on exit."
echo "Jetson fan profile: cool (original config preserved at ${fan_config_backup} when changed)."
