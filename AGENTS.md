This is the project's AGENTS.md

# Working memory
- Documentation has strict ownership: root `README.md` is user/project-facing; `docs/engineering.md` contains only non-obvious internal engineering rules; `docs/cameras.md` owns all camera knowledge; `jetson/jetson.md` owns device operations. Do not add a doc unless the information is useful enough to maintain.
- Proactively maintain `docs/engineering.md` as living engineering memory. When work establishes or changes a durable decision, invariant, rejected path, benchmark protocol, sharp trap, or rerun trigger, update the doc in the same task without waiting to be asked. Prefer replacing/pruning stale guidance over appending an experiment diary; raw logs and transient numbers stay in evidence artifacts unless they explain a lasting decision.
- Keep exactly one tracked project `AGENTS.md`, at repository root. Use it for working memory, sharp traps, current decisions, and facts worth remembering—not polished project documentation.
- There is one production inference implementation under `pipeline/src/smartcampus/`. Previews, benchmarks, replay tools, and Jetson production must reuse it; never create a convenient second YOLO/SCRFD/AdaFace stack. Run `dev.ps1 pipeline check` when pipeline equivalence matters.
- The production engine is the sole camera/model owner. Operator and kiosk processes are IPC clients and must not instantiate inference or capture stacks.
- While both cameras are healthy, `LatestFrameScheduler` emits latest A+B batches. A single-camera batch is valid only after the peer reader is explicitly down. Production `pair_rate_fraction` is `0.98`; `1.0` is diagnostic-only.
- Keep BLAS/OMP at one thread in the production engine. ByteTrack's small Kalman operations otherwise oversubscribe the Orin CPU and materially reduce throughput.
- Capture writers never wait for inference/preview. Treat `ring_no_free_slots` as a backpressure alarm, not a normal operating condition.
- `smartcampus-telemetry.service` may persist bounded operational health only. It must never persist identities, tracks, passage events, frames, or images.
- `smartcampus-recorder.service` is an optional preview/status IPC sidecar only. Keep it off cameras/models/GPU, do not pin it to a CPU, and keep it scheduler-subordinate (`SCHED_IDLE`, bounded CPU/memory, no swap). Orin Nano has no NVENC; the qualified production writer remains `mp4v` unless a new live Jetson benchmark proves a replacement preserves pipeline throughput. Event MP4s rotate every 5 minutes inside one logical event group, and sampling stays phase-aligned without catch-up bursts.
- Passage pending TTLs must advance on normal engine cycles even in a quiet scene; never make pending expiry depend on a future motion-evidence emission.
- Use `dev.ps1` as the supported laptop front door and `dev.ps1 jetson ...` for hardware operations. Machine-specific SSH/config state stays ignored under `.codex/`.
- Normal Vercel production deployment is GitHub-driven: test, commit, push `main`, then verify the resulting deployment. Do not manually `vercel deploy` unless that integration is unavailable or explicitly requested.
- Keep archives local to their owning domain. Archived code is reproducibility/history, not a canonical starting point.
