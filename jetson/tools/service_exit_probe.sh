set -eu
systemctl --user show smartcampus-desktop.service \
  -p ActiveState -p SubState -p MainPID -p NRestarts \
  -p ExecMainCode -p ExecMainStatus -p Result \
  -p ActiveEnterTimestamp -p InactiveEnterTimestamp
journalctl --user -u smartcampus-desktop.service --since '2 hours ago' --no-pager -o short-iso | tail -100 || true
