This is the project's AGENTS.md

# Agent rules

- Keep the docs separated by audience. `docs/engineering.md` is engineering memory: technical decisions, measurements, rejected approaches, and constraints that are not obvious from the code. `AGENTS.md` is working guidance for agents and maintainers. `README.md` is public-facing and should explain the project to someone visiting the GitHub repo, including what it does, what is interesting about it, and how to try or inspect it. Do not turn the README into an internal engineering notebook.
- Read `docs/engineering.md` before changing inference architecture, scheduling, tracking/pose/recognition behavior, or validation methodology. It contains project memory that is intentionally not obvious from code.
- Read `docs/cameras.md` for camera/exposure facts and `jetson/jetson.md` for Jetson deployment/recovery. Do not duplicate those topics elsewhere.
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
- Capture writers must never block inference/capture. Treat camera-ring exhaustion as a fault signal, not a normal queueing mode.
- Telemetry may persist bounded health only; never identities, tracks, passage events, frames, or images.
- Keep the documentation set small. When an experiment rejects or removes an idea, add one concise row to the engineering decision table instead of writing an experiment diary.
- Prefer improving an existing validation or hardware tool over adding one-off probes. Archived tools are for reproducing old decisions, not normal starting points.
- Vercel deployments may use the authenticated CLI from the repository root: use `vercel deploy` for previews and `vercel deploy --prod` for production when explicitly requested. The root `vercel.json` owns the `web/` build, so do not deploy from `web/`. CLI deployments require the commit author’s GitHub identity to be linked to a Vercel account with project/team access; otherwise use the GitHub integration or correct that account linkage. GitHub-driven deployment remains the normal path otherwise.
