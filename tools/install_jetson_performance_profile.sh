#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run with sudo: sudo bash tools/install_jetson_performance_profile.sh" >&2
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

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_helper="${repo_root}/tools/jetson_performance_profile.py"
target_helper="/usr/local/sbin/smartcampus-jetson-performance"
sudoers_target="/etc/sudoers.d/smartcampus-performance"
sudoers_temp="$(mktemp)"
trap 'rm -f "${sudoers_temp}"' EXIT

install -o root -g root -m 0755 "${source_helper}" "${target_helper}"
printf '%s ALL=(root) NOPASSWD: %s *\n' "${target_user}" "${target_helper}" > "${sudoers_temp}"
chmod 0440 "${sudoers_temp}"
visudo -cf "${sudoers_temp}"
install -o root -g root -m 0440 "${sudoers_temp}" "${sudoers_target}"

echo "Installed ${target_helper} for ${target_user}."
echo "SmartCampus Desktop can now activate the balanced GPU+EMC lease on launch and restore it on exit."
