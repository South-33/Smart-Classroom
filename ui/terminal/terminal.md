# Physical terminal

`ui/terminal/` owns the Jetson's local PySide6/Qt screen (`app.py`, `view.py`,
`layout.py`) and the screen-power policy (`power.py`). Its own tests are under
`test/`. The service launches `python -m ui.terminal.app` through the existing
`smartcampus-terminal` launcher, installed by `jetson/deploy/install_services.sh`.
Run `./dev.ps1 test ui/terminal/test -q` on the laptop and check the terminal
service on the Jetson after launcher changes.

The terminal consumes the engine's existing camera/recognition IPC; it does not
own or repeat inference. The dashboard reads `ui.terminal.power` for the same
power state and remote LCD preview cadence, but terminal rendering remains
independent of the browser. See [Jetson operation](../../jetson/jetson.md)
and [dashboard display/streaming](../dashboard/dashboard.md).
