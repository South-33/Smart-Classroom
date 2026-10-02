This is the project's AGENTS.md

## Working here

- Keep `D:\Project\SmartCampus2` on `main`, including through DevSpace or other harnesses; `main` is the only long-lived branch. Check directory, status and worktrees before writing. Preserve unrelated changes.
- Agents may use temporary worktrees and temporary branches when needed. Before finishing, merge completed work back into `main`, verify the integrated result, and remove their temporary worktrees and branches.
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
- `docs/passage.md` is the sole Passage contract. Passage aims for one causal neural model over information already produced by the production person stack: YOLO boxes/confidence, full-frame pose, SFSORT state/lifecycle/association diagnostics, timing and camera role. Do not add ReID, cross-camera identity, a second tracker, new sensors or raw-pixel branches just to patch crossing errors.
- Passage training/fine-tuning/calibration uses synthetic data only. Real recordings are evaluation and diagnosis only: review pixels, freeze source-hash-bound truth, benchmark, then reproduce useful failure modes synthetically before any later model work. Never tune thresholds or weights against the real benchmark.
- Passage is never "finished" because a fixed benchmark passes. Keep expanding reviewed real coverage from retained recordings. The active product loop is `review -> bench -> synthetic train -> bench -> deploy`; model work starts only when there is a concrete reason to improve the current reference.
- Use `dev.ps1 validate passage` for model/benchmark work (`status`, `bench`, `train`) and `dev.ps1 jetson passage-review` for real-recording review. Older review/video/label subcommands are recovery internals, not the normal agent workflow.
- `output/passage/video_reviews/` is disposable video-agent cache, not truth: `passage-review pull` keeps a small local review queue filling (using the faster raw/local or compact/remote transport automatically), and `passage-review save` freezes/wires reviewed labels into the canonical benchmark before retiring each session package. Preserve canonical benchmark sources plus `reviews/`, `jetson_reviews/`, and manifest-referenced replay/trace roots.
- Review recordings candidate-blind when possible. Normal `passage-review pull` skips modern sessions unless camera-local metadata saw person activity on both sides and, when available, bbox/pose evidence reaches the bottom/doorway band on both sides. These are navigation filters, never truth labels. Review preparation must fail closed on paired-video/timing mismatch. Pixels decide truth, and ambiguous footage stays UNKNOWN/deferred. Let the agent choose its inspection method; fix repeated review friction in the shared harness instead of adding one-off scripts.
- The Jetson retains a large paired-camera archive, currently about a month of recordings with tens of hours of person-active footage. Treat that archive as the primary source for expanding the real benchmark and for discovering which physical situations later need synthetic coverage; do not mistake the small committed benchmark for the available real evidence.
- Separate model-development reference from deployment state. `config.json` is the only production policy; `shadow` is observational behavior, not a research stage. Deployment and Jetson performance claims require exact deployed-payload and Jetson evidence.
- Historical Passage replay remains read-only through `dev.ps1 validate passage-history`. Git history owns rejected experiments; do not keep retired research state machines, duplicate active CLIs, or archive folders as competing sources of truth.

## Ownership that must stay singular

- `pipeline/` owns inference/shared validation; `ui/dashboard/` owns the browser-compatible dashboard, `ui/shell/` the thin native window, `ui/terminal/` the physical terminal, and `ui/remote/` validation transport/launching; `jetson/` owns hardware/deployment; `web/` owns enrollment. `operator` and `kiosk` are retired UI product names, not new commands, services or migration aliases.
- Root `config.json` is the single production policy. Device-specific TensorRT artifacts are allowed; a second production config is not. Replay and validation must reuse `pipeline/src/smartcampus/` when claiming production equivalence.
- The engine is the sole camera/model owner. `status.presence` owns the live inside-room snapshot; Attendance owns persisted known-person history; recording sidecars own exact-frame evidence. Disabled Passage is not an occupancy source, and clients must not derive competing ledgers.
- Attendance-to-recording navigation is exact evidence linking, not fuzzy search. The Jetson owns event epoch time; expose a recording link only when that timestamp is inside retained footage coverage, and never silently snap an Attendance click to a nearby clip.
- Automatic recording has one shared free-space reserve. `background` is an internal compatibility name for a bounded pre-roll ring, not historical footage: keep only the newest configured pre-roll chunks and promote them to `context` on an event. Under pressure expire remaining pre-roll before `context` before `event`, oldest first inside each class; active and explicitly protected sessions remain untouchable.
- Keep camera processing latest-only and bounded. Do not wait across ticks to fill a batch. Keep BLAS/OMP at one thread unless Jetson evidence proves a change worthwhile.
- Convex engine subscriptions must use the async Python iterator; the synchronous iterator retains the GIL while waiting and freezes inference.
- Capture writers must not block inference/capture. Ring exhaustion is a fault, not normal queueing. Recorder protection follows engine-down, ring-pressure, memory and thermal faults, not throughput alone.
- Telemetry persists bounded health only, never identities, tracks, Passage events, frames or images.
- Vercel CLI deployment runs from the repo root, where `vercel.json` owns the web build. Use `vercel deploy` for previews and `--prod` only when requested. CLI deployment requires the Git commit author's linked Vercel identity to have project access; GitHub integration remains the normal path.
