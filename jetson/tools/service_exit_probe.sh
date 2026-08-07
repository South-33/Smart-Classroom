set -eu
units=(
  smartcampus-telemetry.service
  smartcampus-engine.service
  smartcampus-kiosk.service
  smartcampus-operator-display.service
  smartcampus-operator.service
)
for unit in "${units[@]}"; do
  echo "=== ${unit} ==="
  systemctl --user show "${unit}" \
    -p ActiveState -p SubState -p MainPID -p NRestarts \
    -p ExecMainCode -p ExecMainStatus -p Result \
    -p ActiveEnterTimestamp -p InactiveEnterTimestamp
done
echo '=== recent service logs ==='
journalctl --user \
  -u smartcampus-telemetry.service \
  -u smartcampus-engine.service \
  -u smartcampus-kiosk.service \
  -u smartcampus-operator-display.service \
  -u smartcampus-operator.service \
  --since '2 hours ago' --no-pager -o short-iso | tail -200 || true
