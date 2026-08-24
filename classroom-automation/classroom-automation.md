# Classroom automation

This folder is the single reference for integrating the existing NUM Room 5
Smart Life installation with the SmartCampus Jetson. The executable controller
remains in [`../jetson/services/tuya_ac.py`](../jetson/services/tuya_ac.py)
because Jetson deployment code is owned by `jetson/`.

## Confirmed architecture

```text
Jetson -> Tuya Singapore cloud -> IR 5 Wi-Fi hub -> Panasonic AC

Smart Life -> GW006 Zigbee gateway -> F3 Pro panel / presence sensor / smart breaker
                                      -> panel's four wired room circuits
```

The AC path is independent of GW006. Earlier on 2026-08-24, `Air` and `IR 5`
were online while GW006 and its Zigbee children were offline. The Jetson still
authenticated, read the AC state, and successfully transmitted the unchanged
state through the dedicated Tuya IR API. After GW006 was physically restarted,
the gateway and F3 Pro returned online and cloud relay commands worked again.

The F3 Pro panel's physical controls continue to work without cloud access
because its room circuits are directly wired. Programmatic light control still
depends on restoring GW006 or deliberately replacing the Zigbee coordinator.
The SET and arrow buttons on the recloser are local protection/configuration
controls; they are not a Jetson API.

## Device inventory

| Smart Life name | Role | Observed state on 2026-08-24 |
| --- | --- | --- |
| Air | Virtual Panasonic AC remote | Online |
| IR 5 | Wi-Fi IR/RF hub for the AC | Online |
| WIFI smart door lock WRB1 | Existing Wi-Fi lock | Online; outside current scope |
| GW006 | Zigbee coordinator | Online after physical restart |
| Multifunction control panel | F3 Pro wired/Zigbee wall panel | Online after gateway restart |
| Human Presence Sensor | Zigbee presence sensor | Offline |
| Security Camera | Smart Life camera | Offline |

Exact device IDs, the linked Smart Life account UID, LAN observations, and
other operational identifiers are in ignored `private/device-inventory.md`.

## Tuya project and APIs

- Project: `SmartCampus2 Classroom Control`
- Industry: Education/Campus
- Data center: Singapore
- Smart Life association: Automatic Link, 7/7 devices
- Cloud endpoint: `https://openapi-sg.iotbing.com`
- Authorized services:
  - IoT Core
  - Authorization Token Management
  - Smart Home Basic Service
  - IR Control Hub Open Service

The generic device-command endpoint exposes misleading AC functions but rejects
commands for this virtual `infrared_ac` device. Use the dedicated IR endpoint:

```text
POST /v2.0/infrareds/{infrared_id}/air-conditioners/{remote_id}/scenes/command
```

Tuya's official references are [IR Control Hub Open Service](https://developer.tuya.com/en/docs/cloud/ir-control-hub-open-service?id=Kb3oe2mk8ya72),
[AC multi-key control](https://developer.tuya.com/en/docs/cloud/358c1fb2c3?id=Kb3oe9fia05y7),
and [request signing](https://developer.tuya.com/en/docs/iot/new-singnature?id=Kbw0q34cs2e5g).

## AC controls

The confirmed state after testing was power on, cooling, 23 C, and medium fan.
Supported values are:

| Control | Values |
| --- | --- |
| Power | on, off |
| Mode | cool, heat, auto, fan, dry |
| Temperature | 16-30 C |
| Fan | auto, low, medium, high |

The controller first reads the virtual state, merges requested changes, and
transmits a complete state. This avoids resetting unspecified mode or fan
settings.

```powershell
.\dev.ps1 jetson exec "python jetson/services/tuya_ac.py status"
.\dev.ps1 jetson exec "python jetson/services/tuya_ac.py set --power on"
.\dev.ps1 jetson exec "python jetson/services/tuya_ac.py set --temperature 22"
.\dev.ps1 jetson exec "python jetson/services/tuya_ac.py set --mode cool --fan high"
.\dev.ps1 jetson exec "python jetson/services/tuya_ac.py set --power off"
```

IR is one-way: a successful API response confirms that the hub accepted and
transmitted the command, not that the physical AC received it. The IR hub needs
power and line of sight to the indoor AC unit.

## F3 Pro relay controls

The restored panel exposes four Boolean data points: `switch_1` through
`switch_4`. Physical testing established that `switch_1` is the front light
circuit and `switch_2` is the back light circuit. Channels 3 and 4 are not
working room loads and the Jetson controller deliberately refuses to command
them. A cloud relay change takes roughly three seconds to appear in a follow-up
status read; do not use very short on/off pulses as a physical test.

```powershell
.\dev.ps1 jetson exec "python jetson/services/tuya_panel.py status"
.\dev.ps1 jetson exec "python jetson/services/tuya_panel.py set --load front --state on"
.\dev.ps1 jetson exec "python jetson/services/tuya_panel.py set --load front --state off"
.\dev.ps1 jetson exec "python jetson/services/tuya_panel.py set --load back --state on"
.\dev.ps1 jetson exec "python jetson/services/tuya_panel.py set --load back --state off"
```

Restarting GW006 is currently required after the gateway loses power and fails
to reconnect by itself.

## Desktop control and automation

The desktop app's **Room** tab talks to the authenticated Jetson remote bridge;
Tuya credentials remain on the Jetson. It exposes only the confirmed front and
back lights plus AC power, temperature, mode, and fan. The AC display is Tuya's
last virtual/transmitted state because the infrared path has no physical
readback.

Optional automation runs in the Jetson bridge even after the desktop closes.
It is disabled by default and supports:

- turning both lights and the AC off after 0-240 configurable empty minutes;
- triggering an arrival preset from either live inside-camera person presence
  or a confirmed doorway entry;
- arrival presets of no action, both lights, both lights plus AC, or restoring
  the exact light and AC setup captured immediately before the last automatic
  empty-room shutdown.

The empty timer uses live YOLO tracks from the configured `inside_cam`. Any
visible track, including a stationary person, refreshes presence. Ten seconds
of continuous absence rearms arrival to prevent detector flicker from repeatedly
turning devices on. Missing/stale engine or inside-camera status pauses
automation instead of treating a camera failure as an empty room.

An empty timeout of `0 min` is quick-test mode. It acts after ten continuous
seconds without an inside-camera track, rather than on one missing detector
sample, so a single YOLO flicker cannot black out an occupied room.

The live policy is stored locally at
`~/.config/smartcampus/room-automation.json`. Keep automation disabled until the
inside camera view and the chosen arrival behavior have been checked in the
physical room.

The restore snapshot is stored separately at
`~/.config/smartcampus/room-last-state.json`. "Automation enabled" means the
rules run continuously on the in-room Jetson, including while the laptop
desktop app is closed; it does not enable or power-cycle the Jetson itself.

## Credentials

Real values are deliberately excluded from Git:

- Laptop: `classroom-automation/private/tuya.env`
- Jetson: `~/.config/smartcampus/tuya.env` with mode `0600`
- Site/Wi-Fi notes: `classroom-automation/private/site.env`

Use [`tuya.env.example`](tuya.env.example) for the required variable names.
Do not move secrets into this Markdown file, the root config, `AGENTS.md`, or
Git history.

## Original handoff PDF

The prior team's document is preserved as
[`reference/smart-classroom-num-veal-sbov.pdf`](reference/smart-classroom-num-veal-sbov.pdf).

- Pages: 13
- Size: 4,447,109 bytes
- SHA-256: `17cd32436a99a26af462aa139a3412503a6656cbbfa88f79615e1dc2987f43bb`

The first and last pages were rendered after the move to verify that the PDF is
readable and complete.
