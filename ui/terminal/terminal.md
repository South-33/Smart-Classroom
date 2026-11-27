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

## Rendering and screen power

Use the raster renderer. OpenGL corrupted both camera panes after its initial
pixel/performance qualification; raster restored clear output. GL remains an
explicit diagnostic override, not a proven production improvement. See the
[earlier GL receipt](../../jetson/receipts/terminal-opengl-accepted-20261014.json).
Keep camera scaling in QPixmap: the QImage trial reduced isolated preparation
cost but increased whole-terminal CPU. The [receipt](../../jetson/receipts/remaining-cpu-rejected-20261018.json)
keeps that rejection. Qualify against actual fullscreen geometry; launch
dimensions are only requests.

The physical DP-1 controller's real EDID prefers 1024x600 at about 59.82 Hz,
which becomes the terminal's intended 600x1024 portrait surface after right
rotation. Do not restore the retired `ConnectedMonitor`/`CustomEDID` override
that forced synthetic 1920x1080 timing; that configuration coincided with
physical-only red/blue display corruption while X11 capture remained clean.
The installed launcher uses `xrandr --auto` before rotation, and terminal-session
activation wakes an asleep sink before restarting GDM so Xorg can read the real
EDID before the saved screen-power policy is restored.

The existing status poll owns the power policy; no separate scheduler is needed.
The terminal allows up to 10 seconds of status staleness before showing
`PIPELINE OFFLINE`. Status publication runs off the inference thread and can
pause briefly on durable attendance/gallery I/O while camera inference and
preview continue; production health checks keep their own stricter freshness
limits.
The dashboard exposes three controls: one manual Screen On/Off switch, Auto and
Daytime. The saved modes are `on`, `off`, `auto` and `daytime`.
Auto wakes only for an admitted outside-person detection, with a
five-source-second hold after the last detection. Brief detections are latched
by the engine; identity, gaze and tracker confirmation are unnecessary. Inside
detections do not extend the timer. Missing, stale or unusable outside
inference does not wake the panel.

Daytime keeps the panel unconditionally on from 07:00 through 18:59:59 campus
time. Outside that window Daytime uses exactly the same outside-person policy as
Auto.

Recording dates and this schedule share the campus-clock owner. Manual On/Off
persists until another mode is selected. Saved choices remain in
`~/.config/smartcampus/display.json`; legacy booleans retain manual meaning.
New installs default to Daytime. Automatic transitions do not write files. X11
idle timers remain disabled. Every wake (manual On, Daytime or Auto activity)
forces the panel on and then disables DPMS; a sleep transition re-enables DPMS
only to force the panel off. The existing once-per-second X11 state read also
repairs DPMS if another actor re-enables it while SmartCampus expects the panel
awake. Reported power is X11 state, not a physical backlight measurement.

Awake/unknown power keeps the configured redraw rate. While X11 reports sleep,
redraws match the remote LCD capture's 4 FPS; one power read per second restores
the normal rate after wake. Cameras, inference and recording continue, and remote
screen viewing does not wake the panel. The [sleep-refresh](../../jetson/receipts/display-sleep-refresh-20261016.json)
and [activity](../../jetson/receipts/lcd-activity-harness-20261018.json) receipts
retain wake/hold and viewer evidence. Quiet CPU savings are not loaded FPS gains.
