This is the project's AGENTS.md

# Agent rules

- Keep docs separated by audience and domain. `docs/engineering.md` is shared engineering memory. `docs/passage.md` is the passage-specific engineering memory and acceptance runbook. `docs/cameras.md` owns camera facts, `jetson/jetson.md` owns Jetson operations, `classroom-automation/classroom-automation.md` owns room-device automation, and `README.md` is public-facing. Do not duplicate domain memory across these files.
- Read `docs/engineering.md` before changing shared inference architecture, scheduling, tracking, pose, recognition, recording, or validation methodology. Read `docs/passage.md` before changing passage detection, entry/exit semantics, passage identity linkage, passage-derived occupancy/attendance behavior, or passage acceptance. When a change crosses both domains, read both.
- Read `docs/cameras.md` for camera/exposure facts and `jetson/jetson.md` for Jetson deployment/recovery. Keep each fact in the narrowest owning document and link to it instead of copying it elsewhere.
- Production runs on the Jetson: benchmarks, validation gates, and any performance claim must be measured there. The laptop is for codebase work only (editing, tests, parity checks); laptop numbers never justify a production change.
- Use `dev.ps1` as the laptop front door and `dev.ps1 jetson ...` for hardware operations. Machine-specific state stays ignored under `.codex/`.
- Keep ownership visible in the tree. `pipeline/` owns inference and shared validation, `ui/` owns desktop, terminal, and remote clients, `jetson/` owns hardware and deployment, and `web/` owns browser enrollment. Domain code, tests, models, validation, and archived experiments belong with that domain when they are not shared.
- UI roles are named `desktop` (monitor/control), `terminal` (physical LCD), and `remote` (transport/launcher). `operator`/`kiosk` are legacy UI names and should appear only in one-time migration compatibility or ordinary human wording.
- There is one production inference implementation under `pipeline/src/smartcampus/`. Replay, previews, validation, and Jetson production must reuse it when claiming production equivalence.
- Root `config.json` is the single production policy. Jetson-local TensorRT artifacts may be machine-specific, but tooling must not generate or preserve a second production config.
- The production engine is the sole camera/model owner. Desktop UI, terminal UI, recorder, and telemetry are IPC clients.
- Convex subscriptions inside the engine must use the async Python iterator; the synchronous iterator retains the GIL while waiting and freezes inference.
- Keep both-camera production latest-only and bounded. Do not add FIFO backlog or intentionally wait across camera ticks to fill a larger batch.
- Keep BLAS/OMP at one thread in the production engine unless a new Jetson validation run proves otherwise.
- Capture writers must never block inference/capture. Treat camera-ring exhaustion as a fault signal, not a normal queueing mode. Do not suspend recording from engine throughput alone; throughput is telemetry, while direct engine-down, ring-pressure, memory, and thermal faults own recorder protection.
- Telemetry may persist bounded health only; never identities, tracks, passage events, frames, or images.
- Keep the documentation set small. When an experiment rejects or removes an idea, add one concise row to the owning decision table in `docs/engineering.md` or `docs/passage.md` instead of writing an experiment diary.
- Prefer improving an existing validation or hardware tool over adding one-off probes. Archived tools are for reproducing old decisions, not normal starting points.
- Vercel deployments may use the authenticated CLI from the repository root: use `vercel deploy` for previews and `vercel deploy --prod` for production when explicitly requested. The root `vercel.json` owns the `web/` build, so do not deploy from `web/`. CLI deployments require the commit author's GitHub identity to be linked to a Vercel account with project/team access; otherwise use the GitHub integration or correct that account linkage. GitHub-driven deployment remains the normal path otherwise.
