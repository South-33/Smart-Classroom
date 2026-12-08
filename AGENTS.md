This is the project's AGENTS.md.

## Working here

- Develop code, tests, web UI, and orchestration on the laptop; measure hardware behavior and performance on the Jetson pilot.
- Launch background tools/training with `Start-Process -WindowStyle Hidden` and redirected logs; redirecting alone can still open a terminal window.
- Work on `main` in one working tree; preserve unrelated changes. Commit one coherent decision at a time locally and push only when requested.
- Use `dev.ps1` for common commands (`dev.ps1 test <path> -q`, `dev.ps1 verify`, `dev.ps1 jetson ...`). Machine state lives in ignored `.codex/`; scratch/generated files live in each owner's ignored `output/` or OS temp—never in `D:\Project` or repo root.
- Move imports, config-relative paths, deployment readers, and durable inputs together; never rewrite historical receipt provenance paths/hashes.
- Keep behavior/failure tests; remove tests that only pin source text, defaults, or retired options. Put temporary code trials in `experiment/<question>/` under the owning stage, then integrate or remove them—git history owns retired experiments.
- Labels, observations, and recordings are durable data. Before finishing, remove scratch files and restore any stopped Jetson services.
- One owner computes a shared result once and publishes it for consumers; reuse prepared data instead of duplicating work across stages or services.

## Domain owners

| Change | Read first |
| --- | --- |
| Pipeline (inference, tracking, pose, recognition, recording, validation) | [Pipeline](pipeline/pipeline.md) |
| Passage (runtime, review, training, evaluation) | [Passage](pipeline/passage/passage.md) |
| Cameras (capture, YUYV/MJPEG, exposure) | [Cameras](pipeline/cameras/cameras.md) |
| Jetson (deploy, services, benchmarks, recovery) | [Jetson](jetson/jetson.md) |
| Classroom (lights, AC, door access, automation) | [Classroom](classroom/classroom.md) |
| Dashboard (UI, API, streaming, caching) | [Dashboard](ui/dashboard/dashboard.md) |
| Terminal (Qt screen UI, screen power) | [Terminal](ui/terminal/terminal.md) |
| Enrollment (browser face enrollment, Convex upload) | [Enrollment](ui/enrollment/enrollment.md) |

## Easy-to-miss boundaries

- Automatic half enrollment must reuse existing full and half-enrolled people; human review labels are evaluation truth, not runtime routing. [current-plan.md](pipeline/recognition/current-plan.md) owns the lifecycle contract and current frozen-v4 status.
- Keep supplied evaluation labels outside live state and report missing independent evidence as unknown accuracy, not zero errors.
- Quiet live FPS does not establish loaded capacity; report completed work and evidence limits with performance claims.
- Start Passage research at [Passage](pipeline/passage/passage.md) using the installed cameras; keep fitting/selection synthetic-only, make heavy multi-scene runs resumable at scene/arm boundaries, and stop once a frozen gate is mathematically unreachable.
- Before freezing a Passage experiment helper, commit it and run `dev.ps1 validate passage-freeze --helper <helper>`, then rerun with `--receipt` after freezing. Zeroed Passage input weights can regrow when an expert is unfrozen—preserve exclusions and verify field invariance.
- `pipeline/passage/review/output/video_reviews/` is disposable; saved labels and observations are durable.
- Vercel projects use separate UI roots (`ui/enrollment`, `ui/dashboard`), each with its own `vercel.json`, sharing the root `backend/` pnpm workspace. Run Vercel CLI from the repo root with the target project linked; use previews unless production is requested.
