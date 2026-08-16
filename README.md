# SmartCampus2

**SmartCampus2 is a real-time, dual-camera smart entry system built to recognize people and understand who actually entered or exited through a doorway.**

Instead of treating a doorway like a single face-recognition camera, SmartCampus combines two synchronized views, person tracking, face recognition, passage reasoning, hosted enrollment, and an edge runtime running on NVIDIA Jetson hardware.

## System at a glance

```mermaid
flowchart TB
    A[Inside camera<br/>1920×1080] --> P[Latest frame pair]
    B[Outside camera<br/>1920×1080] --> P

    P --> Y[1. YOLO26n-Pose / TensorRT<br/>Both camera frames in one batch<br/>Detect people + body keypoints]
    Y --> T[2. ByteTrack<br/>One tracker per camera<br/>Maintain stable person tracks]

    T --> D[3A. Passage reasoning<br/>Track side, direction + camera handoff]
    T --> H[3B. Tracked-person head crops]

    H --> S[4. SCRFD 320×320<br/>Detect + align usable faces]
    S --> F[5. AdaFace IR101 WebFace12M<br/>Batch face embeddings across candidates]
    F --> I[6. Identity matcher<br/>Known identity or unknown]

    D --> E[7. Fuse movement + identity<br/>Produce ENTRY / EXIT event]
    I --> E

    E --> U[Operator UI + local kiosk]
```

While both cameras are healthy, the scheduler sends their latest frames to YOLO together as a **batch of two**. ByteTrack then keeps independent track state for each camera. From there the pipeline has one deliberate split: the **movement branch** determines how a track crossed the doorway, while the **identity branch** uses that tracked person's head region for SCRFD + AdaFace recognition. The two signals meet again only when SmartCampus creates the final entry or exit event.

## Production vision stack

| Layer | Production component | Purpose |
|---|---|---|
| Person perception | **YOLO26n-Pose** | Detect people and body keypoints |
| Tracking | **ByteTrack** | Maintain person tracks across frames |
| Face detection | **SCRFD 320×320** | Find and align usable faces |
| Face recognition | **AdaFace IR101 WebFace12M, RGB-v1** | Produce identity embeddings |
| Passage logic | SmartCampus dual-camera state machine | Reconcile both camera views into entry / exit events |
| Edge inference | **TensorRT + CUDA** | Run the production stack on NVIDIA Jetson |
| Hosted UI | **React + Vite** | Browser enrollment and test interface |
| Hosted state | **Convex** | Enrollment/session state and hosted coordination |
| Local UI | Python desktop clients | Operator view and physical kiosk |
| Automatic recording | Bounded preview/status IPC sidecar | Keep rolling context and higher-rate event clips without camera/model ownership |

The laptop replay tools and the Jetson runtime use the **same production pipeline implementation**. Recorded-video experiments are intended to measure changes before they reach the physical doorway, rather than maintaining a separate “benchmark pipeline.”

## Real-time edge performance

Current production deployment is validated on an **NVIDIA Jetson Orin Nano Super** in the supported 25 W profile.

```text
Camera A (inside)   ~30 FPS capture  ─┐
                                      ├─► dual-camera inference ─► ~28 FPS processed / camera
Camera B (outside)  ~30 FPS capture  ─┘

YOLO pose       TensorRT
Face detector   SCRFD / CUDA
Face embedder   AdaFace / CUDA
Resolution      1920×1080 camera streams
```

Recent post-deployment hardware checks measured approximately:

| Metric | Observed production result |
|---|---:|
| Inside camera delivery | ~30 FPS |
| Outside camera delivery | ~30 FPS |
| Live processed rate | ~28 FPS per camera |
| Camera resolution | 1920×1080 |
| GPU inference | CUDA / TensorRT active |
| Production health | Engine + telemetry + recorder + both cameras healthy |

These are **system measurements from the current deployed doorway hardware**, not synthetic maximum-throughput claims. Actual recognition load, scene complexity, enrollment work, thermals, and camera conditions can change the instantaneous rate.

## How an entry event is produced

```mermaid
flowchart LR
    A[Seen outside] --> B[Tracked through doorway] --> C[Seen inside] --> D[ENTRY]
    E[Seen inside] --> F[Tracked through doorway] --> G[Seen outside] --> H[EXIT]
```

This is why the project uses two cameras: it can reason about a **transition between sides of the doorway**, rather than guessing direction from a single frame.

## Face enrollment

Enrollment is designed to work from a phone or browser.

```mermaid
flowchart LR
    U[Phone / browser] --> S[Move head through the guided sweep]
    S --> P[Keep the best representative poses]
    P --> J[Jetson verifies + embeds faces]
    J --> R[Identity ready for live recognition]
```

The browser captures multiple representative head poses while the user moves naturally. Source images are retained so identity embeddings can be rebuilt if the recognition model or preprocessing contract changes later.

## Interfaces

SmartCampus has three main user-facing surfaces:

- **Hosted web app** — guarded enrollment and browser-based testing. Hosted
  enrollment requires a Convex pilot access code and an explicit notice
  acknowledgement before camera permission is requested.
- **Operator desktop** — live system status, camera previews, attendance/identity state, and controls.
- **Physical kiosk** — lightweight on-device display for the doorway installation.

The desktop clients do not run their own AI stack; the Jetson production engine remains the single camera and model owner.

## Repository layout

```text
pipeline/   production vision runtime, models, config, replay and evaluation
entry/      doorway recording, calibration, labeling and passage evaluation
desktop/    operator and kiosk clients
web/        hosted React app and Convex backend
jetson/     deployment, services, hardware checks and Jetson operations
tests/      automated test suite
docs/       engineering and camera documentation
```

The repository is organized by **what part of the system you want to work on**, rather than by generic `tools/`, `models/`, or `src/` buckets.

## Development

Windows is the primary development environment for the repository.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[prototype,desktop,test]"
pnpm --dir web install
.\dev.ps1 doctor
```

Common commands:

```powershell
.\dev.ps1 test
.\dev.ps1 web-build
pnpm --dir web test
.\dev.ps1 pipeline check
.\dev.ps1 desktop
```

For deeper implementation details, see [`docs/engineering.md`](docs/engineering.md). Camera hardware, exposure behavior, calibration, and camera troubleshooting live in [`docs/cameras.md`](docs/cameras.md). Jetson deployment and recovery are documented in [`jetson/jetson.md`](jetson/jetson.md).
