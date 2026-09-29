This is the project's AGENTS.md

## Working here

- Use `D:\Project\SmartCampus2` on `main`, including through DevSpace or other harnesses. Check directory, status and worktrees before writing; do not create or resume another checkout/branch unless the user requests it. Preserve unrelated changes.
- Use `dev.ps1` as the developer front door and `dev.ps1 jetson ...` for hardware. Machine-specific state stays ignored under `.codex/`; generated experiments and media stay under `output/`.
- This is a fast-moving pilot. Choose the shortest reversible change with relevant tests and exact evidence. Add guards only to protect hardware, live correctness, protected data/credentials, irreversible actions or honest evaluation claims.
- Commit and push coherent checkpoints. Useful local experiments and narrow Jetson updates may use working-tree bytes; verify the actual deployed payload rather than requiring publication first. Full deployment must record and verify its payload.
- Jetson iteration, including stopping/restarting services, is allowed. Prefer off-path `/tmp` benchmarks when the live service is unnecessary, and restore intended services afterward. Claims about Jetson performance require Jetson evidence.
- Before adding a flag, mode, helper, model route or document, check whether an existing owner can do the job. Remove rejected active machinery; Git history/tags own retired experiments, not archive folders or parallel implementations.

## Read the owning document

| Change | Read first |
| --- | --- |
| Shared inference, scheduling, tracking, pose, recognition, recording or validation | [docs/engineering.md](docs/engineering.md) |
| Passage inputs, simulation, training, evaluation, events or deployment | [docs/passage.md](docs/passage.md) |
| Cameras or exposure | [docs/cameras.md](docs/cameras.md) |
| Jetson operations or recovery | [jetson/jetson.md](jetson/jetson.md) |
| Classroom devices or automation | [classroom-automation/classroom-automation.md](classroom-automation/classroom-automation.md) |

- Read both owners when work crosses domains. Update the owning document when a decision changes; receipts hold detailed measurements. Keep `README.md` public-facing and this file limited to non-obvious, actionable memory.
- `docs/passage.md` is the sole Passage contract. Active architecture, capacity, timing and curriculum are mutable; only historical evidence stays immutable. Train/fine-tune/calibrate/fit thresholds on synthetic data only, including inherited weights. Real recordings diagnose failures and guide plausible synthetic reconstructions.
- Passage uses existing YOLO boxes, full-frame pose, SFSORT, timing and camera roles. Do not add a second tracker, ReID, sensors or identity features to patch crossing errors. Separate runtime `mode` from observational `shadow`; do not encode research stages in deployment classes.
- For recording discovery, start with `dev.ps1 validate video inspect`: use saved metadata and bounded adaptive image packets, then zoom ambiguous spans. Exhaustive frame review is for explicit evaluation claims. Fix repeated harness bottlenecks instead of maintaining one-off probes.
- `dev.ps1 validate passage-history` is the read-only front door for historical replay. Do not restore retired research modules to active code just to reproduce an old result.

## Ownership that must stay singular

- `pipeline/` owns inference/shared validation; `ui/` owns desktop, terminal and remote clients; `jetson/` owns hardware/deployment; `web/` owns enrollment. `operator` and `kiosk` are retired UI product names, not new commands, services or migration aliases.
- Root `config.json` is the single production policy. Device-specific TensorRT artifacts are allowed; a second production config is not. Replay and validation must reuse `pipeline/src/smartcampus/` when claiming production equivalence.
- The engine is the sole camera/model owner. `status.presence` owns the live inside-room snapshot; Attendance owns persisted known-person history; recording sidecars own exact-frame evidence. Disabled Passage is not an occupancy source, and clients must not derive competing ledgers.
- Keep camera processing latest-only and bounded. Do not wait across ticks to fill a batch. Keep BLAS/OMP at one thread unless Jetson evidence proves a change worthwhile.
- Convex engine subscriptions must use the async Python iterator; the synchronous iterator retains the GIL while waiting and freezes inference.
- Capture writers must not block inference/capture. Ring exhaustion is a fault, not normal queueing. Recorder protection follows engine-down, ring-pressure, memory and thermal faults, not throughput alone.
- Telemetry persists bounded health only, never identities, tracks, Passage events, frames or images.
- Vercel CLI deployment runs from the repo root, where `vercel.json` owns the web build. Use `vercel deploy` for previews and `--prod` only when requested. CLI deployment requires the Git commit author's linked Vercel identity to have project access; GitHub integration remains the normal path.
