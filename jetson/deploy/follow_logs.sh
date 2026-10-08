#!/usr/bin/env bash
set -u

echo "SmartCampus engine logs (Ctrl+C stops following; it does not stop the pipeline)"
echo
exec journalctl --user-unit=smartcampus-engine.service --follow --lines=150 --output=short-iso
