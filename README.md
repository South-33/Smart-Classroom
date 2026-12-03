# SmartCampus

**Real-time two-camera tracking and face recognition on a Jetson Orin Nano.**

SmartCampus uses one camera inside a room and one outside. It tracks people in both views, recognizes enrolled faces when a good frame is available, and develops anonymous doorway-crossing inference from the existing person and pose observations. Passage emits anonymous entry/exit evidence; named attendance comes from accepted face sightings.

```text
Inside camera  ---\
                  +-> YOLO26n Detect -> TrackTrack -> shared-frame YOLO26n-pose -> MiniFAS PAD -> AdaFace
Outside camera ---/
```

## What it does

- Captures two 1080p camera streams at 30 FPS. Processing targets 30 FPS per camera; loaded performance remains below that target.
- Uses TrackTrack for ordinary same-camera physical continuity, tuned to prefer a brief missing observation over rebinding an established ID to the wrong body.
- Runs Passage from the existing TrackTrack + pose stack without identity features or a second perception system.
- Runs YOLO26n, TrackTrack, YOLO26n-pose on the same detector-sized camera tensor, MiniFAS PAD, and AdaFace on the Jetson with TensorRT and CUDA.
- Prepares face evidence with each camera batch, then runs deferred PAD and AdaFace between batches. Bounded turns prevent recognition and enrollment from starving under load.
- Runs passive presentation-attack detection (PAD) before identity acceptance; confirmed spoof evidence blocks recognition while ambiguous or unavailable PAD evidence fails open.
- Supports guided browser enrollment with React, Convex, shared YOLO pose crops, and AdaFace.
- Collects bounded anonymous face evidence for everyone, including people already enrolled. The dashboard's Profiles page supports review and naming. Automatic grouping is a pilot with unresolved duplicate profiles; [plan.md](plan.md) owns its goal, production bar and remaining work.
- Controls the classroom's verified front/back light circuits and IR air conditioner from the browser dashboard, with Jetson-side open, recognized-only, or hosted-guest room power policy.
- Keeps one production inference implementation. The terminal UI, recorder, browser dashboard, remote validation client, and replay tools reuse it instead of growing separate pipelines.

## Stack

| Part | Used for |
| --- | --- |
| YOLO26n | Person detection |
| TrackTrack | Multi-person tracking from YOLO person boxes only; body ReID and GMC are disabled for the fixed cameras |
| YOLO26n-pose | Body pose and live face alignment, reusing the detector-sized camera frame |
| MiniFASNetV2 | Passive presentation-attack detection (PAD) |
| AdaFace IR101 | Face recognition |
| Jetson Orin Nano Super | Edge inference |
| React + TypeScript + Vite | Multi-user monitoring and control dashboard |
| Starlette + Uvicorn | Same-origin dashboard/API and live preview transport |
| React + Convex | Web enrollment |

## User interfaces

All three UIs have one owner under `ui/`:

| Folder | UI | Where it runs |
| --- | --- | --- |
| [`ui/dashboard/`](ui/dashboard/dashboard.md) | **One** React dashboard with private operator and restricted shared-view profiles | Jetson serves the same build to two permission-separated listeners; optional Vercel public entry redirects to the Jetson shared viewer |
| [`ui/terminal/`](ui/terminal/terminal.md) | Physical Qt terminal for the classroom screen | Jetson terminal service |
| [`ui/enrollment/`](ui/enrollment/enrollment.md) | Browser enrollment website using React + Convex | Vercel + Convex |

The public and private dashboards are **not separate applications**. Server
routes enforce which data and controls each profile may use. Dashboard's
Windows launcher is a shell around the same dashboard, not another UI.

## Try it

```powershell
.\dev.ps1 setup
pnpm install
.\dev.ps1 doctor
.\dev.ps1 test
```

Run `pnpm install` from the repo root. The root manifest selects pnpm; the
workspace file and shared lockfile cover both web apps. `dev.ps1` works in both
Windows PowerShell and PowerShell on Linux; on Linux invoke it with, for example,
`pwsh -NoProfile -File ./dev.ps1 doctor`.

The Windows laptop is the normal interactive development checkout. South keeps an
independent Linux clone for long-running tests and agent work. Both clones use
`main` and one working tree each. Push and pull useful checkpoints, and coordinate
one writer at a time. Keep generated Passage training output on the laptop unless a
specific remote job needs selected inputs.

`dev.ps1 setup` automatically installs the tested CUDA PyTorch build when an
NVIDIA GPU is available. Use `setup cpu` only when you intentionally want a
CPU-only local environment. `doctor` warns when CPU PyTorch is used despite an
available NVIDIA GPU, and reports unusable CUDA installations as errors. These
Windows wheel pins do not replace the Jetson's platform-specific PyTorch build.

Run `.\dev.ps1 dashboard` or `smartcampus` to open the configured Jetson
dashboard in the standalone SmartCampus window. The thin desktop shell only owns
the native window and same-origin navigation boundary; the Jetson still serves
the one production React application and all dashboard APIs. For local UI
development, set `SMARTCAMPUS_REMOTE_URL` to the Jetson URL and run
`pnpm --dir ui/dashboard dev`. The launcher also honors
`SMARTCAMPUS_REMOTE_URL`, so a private HTTPS address such as Tailscale Serve
can replace the direct device URL without another client.

For normal edits, run `.\dev.ps1 test <changed-owner-or-test-file> -q`, then deploy
the affected service. Use `.\dev.ps1 verify` for broad changes; it runs Python
checks, both web test/build suites, and the desktop-shell check. Test folders are
discovered automatically. No test registry or release checklist needs updating.
The Jetson serves the compiled dashboard directly, so the Jetson does not need
Node, Rust, or a separate frontend service. Rust is only required on operator
laptops that build the small standalone shell.

For separate public Vercel sites (enrollment and the restricted viewer), see
[`ui/dashboard/dashboard.md`](ui/dashboard/dashboard.md#two-vercel-projects).
The public dashboard domain redirects to the Jetson's existing authenticated
HTTPS viewer; it is **not** a second host for live camera APIs or recordings.

For focused work, use these entry points; each domain owns its detailed command help:

| Task | Command |
| --- | --- |
| Discover validation tools | `.\dev.ps1 validate --help` |
| Passage development | `.\dev.ps1 validate passage --help` |
| Review recorded footage | `.\dev.ps1 jetson passage-review --help` |
| Test one Python domain or file | `.\dev.ps1 test <path> -q` |
| Jetson operations | `.\dev.ps1 jetson help` |

Development and completed work use the same checkout on `main`.
Each owner keeps its ignored generated files in `output/` and durable inputs in
`data/`. Recordings live under `pipeline/recording/data`. Preserve
evidence needed to reproduce a result. `.\dev.ps1 clean` removes disposable test,
Python and build caches; it preserves `data/` and `output/` evidence, including
historical root outputs, and does not traverse dependencies or linked directories.

## More detail

- [`pipeline/pipeline.md`](pipeline/pipeline.md) for shared engineering decisions and measured constraints.
- [`pipeline/passage/passage.md`](pipeline/passage/passage.md) for Passage inputs, the synthetic training loop, real diagnostics and Jetson evaluation.
- [`pipeline/cameras/cameras.md`](pipeline/cameras/cameras.md) for camera setup and exposure policy.
- [`jetson/jetson.md`](jetson/jetson.md) for deployment, health checks, and recovery.
- [`classroom/classroom.md`](classroom/classroom.md)
  for verified Room 5 device mappings, automation semantics, and gateway recovery.
- [`ui/dashboard/dashboard.md`](ui/dashboard/dashboard.md) for dashboard development, APIs and streaming.
