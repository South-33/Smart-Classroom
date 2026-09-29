# SmartCampus

**Real-time two-camera tracking and face recognition on a Jetson Orin Nano.**

SmartCampus uses one camera inside a room and one outside. It tracks people in both views, recognizes enrolled faces when a good frame is available, and develops anonymous doorway-crossing inference from the existing person and pose observations. Passage currently runs in shadow mode; named attendance comes from accepted face sightings.

```text
Inside camera  ---\
                  +-> YOLO26n Detect -> SFSORT -> shared-frame YOLO26n-pose -> MiniFAS PAD -> AdaFace
Outside camera ---/
```

## What it does

- Tracks multiple people across two 1080p cameras at about 30 paired frames per second.
- Uses SFSORT for ordinary same-camera continuity and a conservative CPU appearance cue for short-lived provisional recovery after rare tracker fragmentation or ambiguity.
- Runs Passage from the existing SFSORT + pose stack without identity features or a second perception system.
- Runs YOLO26n, SFSORT, YOLO26n-pose on the same detector-sized camera tensor, MiniFAS PAD, and AdaFace on the Jetson with TensorRT and CUDA.
- Keeps face recognition off the critical path. AdaFace runs when there is GPU room instead of delaying fresh camera frames.
- Runs passive presentation-attack detection (PAD) before identity acceptance; confirmed spoof evidence blocks recognition while ambiguous or unavailable PAD evidence fails open.
- Supports guided browser enrollment with React, Convex, SCRFD, and AdaFace.
- Controls the classroom's verified front/back light circuits and IR air conditioner from the remote desktop, with Jetson-side open, recognized-only, or hosted-guest room power policy.
- Keeps one production inference implementation. The terminal UI, recorder, desktop UI, remote viewer, and replay tools reuse it instead of growing separate pipelines.

## Stack

| Part | Used for |
| --- | --- |
| YOLO26n | Person detection |
| SFSORT | Multi-person tracking from YOLO person boxes only |
| YOLO26n-pose | Body pose and live face alignment, reusing the detector-sized camera frame |
| MiniFASNetV2 | Passive presentation-attack detection (PAD) |
| AdaFace IR101 | Face recognition |
| SCRFD | Enrollment face detection |
| Jetson Orin Nano Super | Edge inference |
| Tauri + React | Desktop monitor and control client |
| React + Convex | Web enrollment |

## Try it

```powershell
.\dev.ps1 setup
pnpm --dir web install
pnpm --dir ui/desktop install
.\dev.ps1 doctor
.\dev.ps1 test
```

`dev.ps1 setup` automatically installs the tested CUDA PyTorch build when an
NVIDIA GPU is available. Use `setup cpu` only when you intentionally want a
CPU-only local environment. `doctor` warns when CPU PyTorch is used despite an
available NVIDIA GPU, and reports unusable CUDA installations as errors. These
Windows wheel pins do not replace the Jetson's platform-specific PyTorch build.

Run `.\dev.ps1 desktop --remote <jetson-host>` for the desktop client. Run
`.\dev.ps1 help` for validation, web builds, and Jetson commands.

Use `.\dev.ps1 verify` to run Python checks, both client test suites and builds,
and the native Tauri check. This requires the Rust/Tauri development toolchain
as well as the dependencies above; it does not replace Jetson qualification.

For focused work, use these entry points; each domain owns its detailed command help:

| Task | Command |
| --- | --- |
| Discover validation tools | `.\dev.ps1 validate --help` |
| Passage development | `.\dev.ps1 validate passage --help` |
| Review recorded footage | `.\dev.ps1 validate video inspect --help` |
| Test one Python domain or file | `.\dev.ps1 test <path> -q` |
| Jetson operations | `.\dev.ps1 jetson help` |

The checkout stays on `main`. `output/` contains ignored datasets, recordings, models
and experiment results; preserve evidence needed to reproduce a result. Generated
caches/build output can be removed with `.\dev.ps1 clean`.

## More detail

- [`docs/engineering.md`](docs/engineering.md) for shared engineering decisions and measured constraints.
- [`docs/passage.md`](docs/passage.md) for Passage inputs, the synthetic training loop, real diagnostics and Jetson evaluation.
- [`docs/cameras.md`](docs/cameras.md) for camera setup and exposure policy.
- [`jetson/jetson.md`](jetson/jetson.md) for deployment, health checks, and recovery.
- [`classroom-automation/classroom-automation.md`](classroom-automation/classroom-automation.md)
  for verified Room 5 device mappings, automation semantics, and gateway recovery.
