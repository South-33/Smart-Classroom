# Development Guide

This is the shortest path from a fresh terminal to useful SmartCampus work. The desktop app is the primary product surface; `web/` is the hosted phone-enrollment app; `student-app/` is experimental; the Jetson is a remote hardware runner.

## Everyday Commands

From the repository root on Windows:

```powershell
.\dev.ps1                 # show commands
.\dev.ps1 doctor          # check Python, package import, Node/pnpm, Git, and SSH tools
.\dev.ps1 desktop         # launch with this repo's .venv
.\dev.ps1 test            # run the Python test suite
.\dev.ps1 test tests/test_camera_controls.py -q
.\dev.ps1 web-build       # production-build web/
.\dev.ps1 clean           # remove caches and generated web build output only
.\dev.ps1 link status     # inspect direct Ethernet and USB-C Jetson links
```

`start-desktop.bat` remains the double-click launcher. The global `smartcampus-desktop` command is convenient, but `dev.ps1 desktop` and `start-desktop.bat` are safer during development because they always use this checkout's `.venv` and current source.

## Initial Laptop Setup

Use Python 3.10 or newer. On this project, GPU package compatibility matters more than using the newest Python release.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
.\dev.ps1 doctor
```

Do not use the laptop install command on Jetson. JetPack requires NVIDIA-compatible PyTorch and ONNX Runtime builds; use [jetson.md](jetson.md).

## Configuration Ownership

- `src/smartcampus/config.py`: portable defaults and schema source of truth.
- `config.example.json`: fresh-install example, tested against portable defaults.
- `config.json`: calibrated laptop deployment.
- `.codex/jetson_runtime_config.json`: ignored, generated Jetson deployment.
- `.codex/jetson.env`: ignored laptop-to-Jetson connection settings.
- `configs/jetson.env.example`: safe template for that connection file.

> [!NOTE]
> **Why are `config.json` and `.codex/jetson_runtime_config.json` separate?**
> They contain platform-specific differences that would crash if shared:
> * **Camera Drivers**: Laptop config uses Windows `DirectShow/MSMF`, while Jetson uses Linux `V4L2`.
> * **Models**: Laptop uses generic CPU PyTorch models (like `.pt` files), while Jetson uses hardware-accelerated TensorRT engines (like `.engine` files) with absolute `/home/jetsonnum` Linux paths.
> * **Syncs**: Keeping `.codex/` git-ignored ensures that laptop development syncs never overwrite your Jetson's local hardware calibrations and doorway coordinates.

Relative model and tracker paths resolve from the selected config file, not the terminal's current directory.

## Jetson Workflow

Keep source edits on the laptop and treat the Jetson as a hardware runner:

```powershell
.\dev.ps1 jetson deploy
.\dev.ps1 jetson check
.\dev.ps1 jetson doctor
.\dev.ps1 jetson vnc
.\dev.ps1 jetson desktop status
```

Use `deploy` for the normal edit-to-hardware loop. It checks the connection, syncs the safe default payload, then automatically discovers and verifies the Jetson cameras with the device-local runtime config. Use `check` when the code is already deployed. New contributors should start with these commands; `plan`, `sync`, `shell`, `exec`, and `script` are escape hatches for unusual work.

The 24/7 detached stack is managed with `dev.ps1 jetson desktop install|status|restart|logs|uninstall`; the command now owns the engine, physical kiosk, independent virtual operator display, and external-engine desktop as one recovery contract. See [jetson.md](jetson.md).

The first setup step is copying `configs/jetson.env.example` to `.codex/jetson.env` and replacing its local values. Put the stable Tailscale address first in `JETSON_HOSTS`, followed by LAN and cable-only fallbacks. Every helper selects the first endpoint with a reachable SSH port, so moving between school, home, Ethernet, and USB does not require editing config or setting an environment variable. `SMARTCAMPUS_JETSON_HOST` remains available as a one-command override. Do not put passwords, private URLs, or tokens in tracked files.

Install the optional Windows logon supervisor once with `dev.ps1 jetson vnc install`. It silently keeps `localhost:5904` forwarded to the Jetson's independent `1920x1080` operator display on `localhost:5901`, reconnects after reboots or route changes, and leaves no terminal open. `dev.ps1 jetson vnc` opens that operator desktop; `dev.ps1 jetson vnc screen` opens the physical `:0` mirror through the legacy `5902 -> 5900` tunnel when visual kiosk verification is needed. Use `status` or `uninstall` to inspect or remove the supervisor.

Use `plan` before any sync containing model or fixture switches. Normal `deploy`/`sync` preserves the Jetson's `.codex`, `.venv`, runtime state, output, generated TensorRT engines, root model artifacts, downloaded models, and Node dependencies without resending them. See [jetson.md](jetson.md) for installation, performance profiles, camera bring-up, and benchmark evidence.

### Working Without Wi-Fi

The preferred offline link is a direct Ethernet cable. The Jetson profile uses `192.168.77.2/24`; from an Administrator PowerShell on the laptop:

```powershell
.\dev.ps1 link ethernet
.\dev.ps1 jetson doctor
```

Restore the laptop's wired adapter before reconnecting it to a normal DHCP network:

```powershell
.\dev.ps1 link dhcp
```

USB-C device mode is the cable-only fallback. NVIDIA exposes the Jetson as `192.168.55.1`; Windows normally receives `192.168.55.100`. If Windows falls back to a `169.254.x.x` address, connect a data-capable USB cable and run:

```powershell
.\dev.ps1 link usb
.\dev.ps1 jetson doctor
```

The USB-C connector is data-only on the Orin Nano developer kit, so keep the Jetson on its normal DC power supply.

## Repository Map

| Path | Purpose |
| --- | --- |
| `src/smartcampus/` | Shared Python runtime, desktop app, camera pipeline, identity, doorway logic |
| `tests/` | Python behavior and repository-contract tests |
| `tools/` | Benchmarks, calibration, simulation, and Jetson helpers |
| `configs/` | Tracked portable runtime assets and safe templates |
| `web/` | Hosted React enrollment app and Convex functions |
| `student-app/` | Experimental Expo enrollment client |
| `docs/` | Focused runbooks and retained design evidence |
| `data/`, `models/`, `output/`, `tmp/` | Local runtime/model/generated state; mostly ignored |

## Which Document

- `README.md`: current pipeline, model decisions, benchmark ledger, and product quick start.
- `camera.md`: physical camera selection, optics, control policy, and calibration.
- `docs/doorway-entry-contract.md`: authoritative observable-motion labels, pairing rules, edge cases, and pilot gate.
- `docs/jetson.md`: Jetson setup, remote operation, performance, and deployment validation.
- `docs/guest-memory-and-template-quality.md`: guest-memory rationale, implementation status, risk model, and validation backlog.
- `AGENTS.md`: only non-obvious, costly-to-rediscover engineering constraints.

When a measurement changes a decision, update the owning document instead of repeating the result in several files.
