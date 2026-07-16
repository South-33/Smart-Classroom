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

Relative model and tracker paths resolve from the selected config file, not the terminal's current directory.

## Jetson Workflow

Keep source edits on the laptop and treat the Jetson as a hardware runner:

```powershell
.\dev.ps1 jetson doctor
.\dev.ps1 jetson plan
.\dev.ps1 jetson sync
.\dev.ps1 jetson smoke
.\dev.ps1 jetson shell
```

The first setup step is copying `configs/jetson.env.example` to `.codex/jetson.env` and replacing its local values. Do not put passwords, private URLs, or tokens in tracked files.

Use `plan` before any sync containing model or fixture switches. Normal sync preserves the Jetson's `.codex`, `.venv`, runtime state, output, generated TensorRT engines, root model artifacts, downloaded models, and Node dependencies without resending them. See [jetson.md](jetson.md) for installation, performance profiles, camera bring-up, and benchmark evidence.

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
- `docs/jetson.md`: Jetson setup, remote operation, performance, and deployment validation.
- `docs/guest-memory-and-template-quality.md`: guest-memory rationale and risk model.
- `docs/guest-memory-mvp-plan.md`: guest-memory implementation and validation status.
- `AGENTS.md`: only non-obvious, costly-to-rediscover engineering constraints.

When a measurement changes a decision, update the owning document instead of repeating the result in several files.
