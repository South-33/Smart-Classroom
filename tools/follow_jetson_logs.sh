#!/usr/bin/env bash
set -u

echo "SmartCampus live service logs (Ctrl+C stops following; it does not stop the app)"
echo
exec journalctl --user-unit=smartcampus-desktop.service --follow --lines=150 --output=short-iso
