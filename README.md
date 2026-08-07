# SmartCampus2

SmartCampus2 is a dual-camera smart entry system for recognizing people and understanding doorway entry/exit events in real time.

It combines person detection and tracking, face recognition, doorway reasoning, hosted face enrollment, an operator interface, and a Jetson edge runtime.

## What it does

- Detects and tracks people from two doorway cameras.
- Recognizes enrolled identities with SCRFD + AdaFace.
- Reconciles inside/outside camera evidence into entry and exit events.
- Supports phone-based face enrollment through the hosted web app.
- Runs the production vision stack on an NVIDIA Jetson.
- Provides kiosk and operator interfaces for local use.
- Includes recorded-video replay and evaluation tools for measuring changes before deployment.

## Project layout

```text
pipeline/   production vision/runtime code and pipeline evaluation
entry/      doorway recording, calibration, labeling, and entry evaluation
desktop/    operator and kiosk applications
web/        hosted web application and Convex backend
jetson/     Jetson deployment, services, hardware checks, and diagnostics
tests/      automated tests
docs/       engineering and camera documentation
```

## Technology

The current production stack uses YOLO pose detection/tracking, SCRFD face detection, AdaFace IR101 WebFace12M embeddings, a Python edge runtime, React/Vite for the hosted interface, Convex for hosted state, and TensorRT/CUDA acceleration on Jetson.

## Development setup

Windows is the primary development environment for this repository.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
pnpm --dir web install
.\dev.ps1 doctor
```

Useful commands:

```powershell
.\dev.ps1 test
.\dev.ps1 web-build
.\dev.ps1 pipeline check
.\dev.ps1 desktop
```

For contributors working on the internals, see [`docs/engineering.md`](docs/engineering.md). Camera-specific hardware and calibration information lives in [`docs/cameras.md`](docs/cameras.md).
