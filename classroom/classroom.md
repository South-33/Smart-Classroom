# Classroom

Operational reference for the NUM Room 5 Smart Life integration. Code lives in
`classroom/`; this folder holds code, tests, site-specific facts and ignored credentials.

## System boundary

```text
Dashboard Room tab
  -> authenticated SmartCampus dashboard/API service on the Jetson
  -> Jetson-side room controller and automation policy
  -> Tuya Singapore cloud
       -> GW006 Zigbee gateway -> F3 Pro -> wired front/back lights
       -> IR 5 Wi-Fi hub -> Panasonic AC (one-way infrared)
```

The laptop never receives Tuya credentials and is not required after a policy
is saved. The production engine remains the only camera/model owner; room
automation reads its bounded `status.json` output rather than opening cameras
or running another detector.

The AC path does not use GW006. If the gateway is offline, the lights are
unavailable through Tuya but AC control can still work through IR 5. The wall
panel's physical buttons still operate its wired circuits while the cloud path
is down.

## Verified control surface

| UI control | Tuya path | Verified mapping or constraint |
| --- | --- | --- |
| Front lights | F3 Pro `switch_1` | Wired front light circuit |
| Back lights | F3 Pro `switch_2` | Wired back light circuit |
| AC | IR scene command through `IR 5` | Power; 16-30 C; cool/heat/auto/fan/dry; auto/low/medium/high fan |
| Door | Local door-access controller (`classroom/door.py`) | Automatic recognition/policy unlock plus operator manual override (`manual_unlocked`) |

F3 Pro `switch_3` and `switch_4` are intentionally blocked because no working
room loads were verified on them. The Human Presence Sensor is not an
automation input; it was offline during integration and has not been qualified.
The recloser's SET/arrow buttons configure local protection and are not a
Jetson control interface.

A successful F3 command is returned optimistically; Tuya's follow-up relay
status has been observed to trail it by roughly three seconds. The iot-03
command endpoint has also acknowledged a command that never reached relay
state, so the controller replays the same idempotent desired state once through
Tuya's standard device-command endpoint. Do not diagnose the circuit with short
on/off pulses or treat one immediate stale refresh as a failed command.

IR has no physical readback. The AC state shown in the dashboard is the last
virtual state accepted by Tuya, not proof that the indoor unit received the IR
signal. Keep IR 5 powered with line of sight to the AC.
Room status separately reads the IR hub's direct Tuya `online` flag. When the
hub is offline, keep the last virtual AC state visible for context but disable
AC editing/sending in the dashboard and label the fault as `IR hub offline`;
working light controls remain independent.
Tuya's F3 child-device `online` flag can lag even while its relay snapshot is
readable and desired-state commands succeed. Automation keeps using that flag
conservatively when capturing a restore baseline, but manual dashboard buttons
remain available when both mapped relay values are present; a failed command is
still surfaced to the operator.
Room status isolates expected Tuya failures per physical path: `ac_error` does
not clear a valid light snapshot, and `lights_error` does not clear the virtual
AC state. Only simultaneous failures make the whole room-control status
unavailable.

## Automation behavior

The Jetson polls production status every 0.5 seconds. Tuya commands add
cloud/gateway latency after a trigger; local polling should contribute no more
than about half a second. Light changes are batched into one panel request. AC
and lights are treated as independent paths, and AC commands are sent first so
an offline GW006 cannot delay an AC shutdown.

Current room presence has one live source: the engine publishes
`status.presence`, a stateless projection of usable current `inside_cam` tracks.
The LCD, dashboard, and room automation consume that same projection instead of
building separate occupancy ledgers. If the engine/inside camera is stale,
uninitialized, dark-gated, or otherwise unavailable, presence is unavailable
and automation pauses; unavailable never means empty. Passage events do not
drive room occupancy. Any future off-screen occupancy integration must change
this status contract deliberately rather than merging two room-state managers.
Door egress uses that same live presence snapshot; outside authorization still
uses current outside-track pose geometry plus accepted identity because it must
resolve the frontmost person requesting access.

The dashboard exposes three room power modes:

| Mode | Power remains active while |
| --- | --- |
| Open room | Anyone is inside, recognized or unknown |
| Recognized people only | At least one enabled enrolled identity remains inside; unknown people alone do not qualify |
| Recognized host + guests | A recognized person has started the current occupied session; their unknown guests stay permitted until everyone in that session leaves |

"Recognized" currently means any enabled enrolled identity. The finished lock
integration should replace that predicate with a room-specific allowlist. Open
mode can admit anyone; the other two modes unlock only for an allowed identity.
Hosted-guest mode differs after the host exits: current guests keep power until
the room fully empties, but a later unknown arrival cannot inherit that ended
session.

An empty timeout of `0 min` is quick-test mode and requires three continuous
seconds without permitted occupancy. Lights and AC have separate vacancy
deadlines. At the light deadline, the Jetson captures only the two confirmed
light states and switches the lights off. At the AC deadline it sends a direct
IR power-off command. A permitted return cancels any later shutdown action.
`Restore last lights` restores the light snapshot when the selected mode becomes
active again. AC is never part of restore because IR has no physical readback.
To turn the AC on automatically on arrival, use `Use fixed setup`, which sends
an explicit AC configuration. Failed light and AC commands are retried independently.

Policy and restore state are Jetson-local:

```text
~/.config/smartcampus/room-automation.json
~/.config/smartcampus/room-last-state.json
~/.config/smartcampus/room-session-state.json
```

The session file stores only the hosted-guest latch, never identity or track
history, so a remote-bridge restart does not revoke guests while the room is
still occupied.

## Local BLE IR transport

`classroom/tuya/ble.py` is the narrow local transport for IR 5. It has been
hardware-verified on the Jetson for authenticated DP201 string writes and status reads over BLE.
It also owns bounded IR learn mode (DP201 `study` / DP202 capture / `study_exit`) so physical
calibration does not need a second Tuya protocol implementation.
The room controller does not use it for AC commands yet: enable that path only
after a real Smart Life `send_ir` payload for this Panasonic profile has been
captured and verified. Runtime BLE credentials stay in the private Jetson env as
`TUYA_IR_BLE_ADDRESS`, `TUYA_IR_BLE_UUID`, and `TUYA_IR_BLE_LOCAL_KEY`; never
commit their values.

## Tuya protocol details

Use the dedicated AC endpoint; the generic device-command endpoint exposes
misleading functions for the virtual `infrared_ac` device but rejects them:

```text
POST /v2.0/infrareds/{infrared_id}/air-conditioners/{remote_id}/scenes/command
```

Partial manual AC edits are merged with Tuya's virtual state before sending a
complete scene. Automatic AC shutdown does not read that virtual state; it sends
a direct power-off scene. Fixed arrival presets send a complete AC scene. Light
restores use one generic device-command request containing both Boolean switch
commands.

Tuya project requirements: Singapore data center, the Smart Life account linked
to the project, and IoT Core, Authorization Token Management, Smart Home Basic
Service, plus IR Control Hub Open Service. Official references:
[IR Control Hub Open Service](https://developer.tuya.com/en/docs/cloud/ir-control-hub-open-service?id=Kb3oe2mk8ya72),
[AC multi-key control](https://developer.tuya.com/en/docs/cloud/358c1fb2c3?id=Kb3oe9fia05y7),
and [request signing](https://developer.tuya.com/en/docs/iot/new-singnature?id=Kbw0q34cs2e5g).

## Verification and recovery

Read state before sending commands, and use an idempotent command when testing
connectivity so the occupied room does not unexpectedly change:

```powershell
.\dev.ps1 jetson health
.\dev.ps1 jetson exec "python -m classroom.tuya.panel status"
.\dev.ps1 jetson exec "python -m classroom.tuya.ac status"
```

Targeted manual commands:

```powershell
.\dev.ps1 jetson exec "python -m classroom.tuya.panel set --load front --state on"
.\dev.ps1 jetson exec "python -m classroom.tuya.panel set --load back --state off"
.\dev.ps1 jetson exec "python -m classroom.tuya.ac set --temperature 22 --mode cool --fan medium"
```

If lights disappear from Smart Life while `Air` remains online, check GW006
first. Its observed failure mode is remaining offline after power returns; a
physical gateway restart restored the F3 Pro and relay commands. If an AC API
call succeeds but the unit does not react, check IR 5 power and line of sight.

After changing controller or automation code, deploy through `dev.ps1`, run the
targeted Jetson tests, and restart only the remote bridge; the inference engine
does not need a restart:

```powershell
.\dev.ps1 jetson sync -Only "classroom/automation.py,classroom/control.py,classroom/tuya/panel.py"
.\dev.ps1 jetson exec ".venv/bin/python -m pytest classroom/test/test_room_automation.py classroom/test/test_room_control.py classroom/test/test_tuya_panel.py -q"
.\dev.ps1 jetson exec "systemctl --user restart smartcampus-remote.service && systemctl --user is-active smartcampus-remote.service"
```

## Private material and original handoff

Real credentials and identifiers stay out of Git:

- laptop staging: `classroom/private/tuya.env`;
- Jetson runtime: `~/.config/smartcampus/tuya.env`, mode `0600`;
- device IDs/account UID: `classroom/private/device-inventory.md`;
- site/Wi-Fi notes: `classroom/private/site.env`.

[`tuya.env.example`](tuya.env.example) documents variable names. Never copy
values into root config, tracked Markdown, `AGENTS.md`, or Git history.

