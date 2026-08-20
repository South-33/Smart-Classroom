This is the project's AGENTS.md

# Agent rules

- Read `docs/engineering.md` before changing inference architecture, scheduling, tracking/pose/recognition behavior, or benchmark methodology. It contains project memory that is intentionally not obvious from code.
- Read `docs/cameras.md` for camera/exposure facts and `jetson/jetson.md` for Jetson deployment/recovery. Do not duplicate those topics elsewhere.
- Use `dev.ps1` as the laptop front door and `dev.ps1 jetson ...` for hardware operations. Machine-specific state stays ignored under `.codex/`.
- There is one production inference implementation under `src/smartcampus/`. Replay, previews, benchmarks, and Jetson production must reuse it when claiming production equivalence.
- Root `config.json` is the single production policy. Jetson-local TensorRT artifacts may be machine-specific, but tooling must not generate or preserve a second production config.
- The production engine is the sole camera/model owner. Operator, kiosk, recorder, and telemetry are IPC clients.
- Keep both-camera production latest-only and bounded. Do not add FIFO backlog or intentionally wait across camera ticks to fill a larger batch.
- Keep BLAS/OMP at one thread in the production engine unless a new Jetson benchmark proves otherwise.
- Capture writers must never block inference/capture. Treat camera-ring exhaustion as a fault signal, not a normal queueing mode.
- Telemetry may persist bounded health only; never identities, tracks, passage events, frames, or images.
- Keep the documentation set small. `README.md` is project-facing; `docs/engineering.md` is non-obvious engineering memory. When an experiment rejects or removes an idea, add one concise row to the decision table instead of writing an experiment diary.
- Prefer improving an existing evaluation/hardware harness over adding repeated one-off probes. Archived tools are context/reproducibility, not canonical starting points.
- Normal Vercel production deployment is GitHub-driven. Do not manually deploy with Vercel unless that integration is unavailable or explicitly requested.
