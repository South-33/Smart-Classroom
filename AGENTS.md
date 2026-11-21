This is the project's AGENTS.md.

## Working here

- Develop normal code, tests, web UI, and orchestration on the laptop by default. Use the synchronized South clone for long-running or unattended agent/test work, and keep large ignored Passage training outputs on the laptop unless a remote task explicitly needs selected inputs. Measure hardware behavior and performance on the Jetson pilot.
- On this laptop, Windows Terminal new windows belong on the integrated BOE display (`DISPLAY2`, currently X=2560..4479), not the MSI external primary (`DISPLAY1`). Its per-user `settings.json` has `"initialPosition": "2700,120"` (verified with a new-window launch); the pre-change backup is ignored under `.codex/terminal-settings-before-laptop-placement-20261109.json`. Recheck hardware IDs and coordinates when monitor layout changes.
- Launch background tools/training with `Start-Process -WindowStyle Hidden` and redirected logs; redirecting alone can still open a terminal window.
- Keep the laptop and South clones on `main` when idle; use temporary feature/handoff branches and South-side worktrees for offloaded agent jobs. Check directory, status and worktrees before writing. Preserve unrelated changes.
- Agents may use temporary worktrees and temporary branches when needed. Before finishing, merge completed work back into `main`, verify the integrated result, and remove their temporary worktrees and branches.
- Use `dev.ps1` for common commands and `dev.ps1 jetson ...` for hardware. Machine-specific state stays ignored under `.codex/`; generated files and scratch stay in their owner's ignored `output/`, or OS temp when no owner applies. Never use `D:\Project` or a root scratch folder.
- Move imports, config-relative paths, package/deployment readers and durable inputs together. Historical receipt paths and hashes describe the original run; do not rewrite that provenance to match a new layout.
- Use a short edit → focused check → deploy loop: `dev.ps1 test <owner-or-test-file> -q`; use `dev.ps1 verify` for broad changes. Test discovery is automatic. Keep behavior/failure tests; remove tests that only pin source text, duplicate defaults or retired options.
- Add a guard only for a real failure case: hardware, live correctness, protected data, irreversible actions or honest evaluation claims. Routine changes need no extra approval, document or benchmark step.
- Commit and push one useful decision at a time. Keep exploratory commits in temporary worktrees and fold setup and retries into the result. Verify files sent to the Jetson, including uncommitted updates. Full deployments record and check the payload.
- Jetson iteration, including service restarts, is allowed. Prefer off-path `/tmp` benchmarks when live services are unnecessary; restore intended services afterward.
- Before adding a flag, mode, helper, model route or document, check whether an existing owner can do the job. Git history owns retired experiments; remove rejected active machinery rather than creating archive folders or parallel implementations.
- Put a code trial in `experiment/<question>/` under the smallest changed owner. Before finishing, integrate accepted code, keep useful measurements and lessons with that owner, then remove the trial. Labels, observations and recordings are durable data; do not treat them as scratch files.
- Before finishing, remove your scratch code/output and restore any services you stopped.

## Design decisions

- Worker first: identify the data and operations needed to build, change, diagnose, verify and recover the system. Improve the existing harness when required evidence is missing instead of guessing.
- Manager second: provide those needs through clear owners, a few powerful tools, simple defaults and accessible raw evidence. Combine or remove duplicate code, configs, docs and low-value tests; extra machinery must earn its cost.
- Shared work: one owner computes a result once for the same inputs and settings, then consumers read it. Reuse prepared data and published results instead of repeating work per consumer. Preserve freshness, quality and buffer lifetime; different required outputs can need different work.

## Read the owner before changing its domain

| Change | Read first |
| --- | --- |
| Shared inference, scheduling, tracking, pose, recognition, recording or validation | [pipeline/pipeline.md](pipeline/pipeline.md) |
| Passage runtime, review, training or evaluation | [pipeline/passage/passage.md](pipeline/passage/passage.md) |
| Cameras or exposure | [pipeline/cameras/cameras.md](pipeline/cameras/cameras.md) |
| Jetson deployment, operations or recovery | [jetson/jetson.md](jetson/jetson.md) |
| Classroom devices or automation | [classroom/classroom.md](classroom/classroom.md) |
| Dashboard UI, API or streaming | [ui/dashboard/dashboard.md](ui/dashboard/dashboard.md) |
| Physical terminal UI or screen power | [ui/terminal/terminal.md](ui/terminal/terminal.md) |
| Hosted face enrollment website | [ui/enrollment/enrollment.md](ui/enrollment/enrollment.md) |

Read the relevant owners when work crosses domains. Keep current values in code/config, decisions and open work in the existing owner document, reusable measurements in receipts, and retired work in Git. Use status/audit commands for inventories. Update docs when their contract or decision changes; skip routine check logs, folder/test registries and new plan files.

Keep `README.md` as the entry point. A note belongs here only when it is non-obvious, costly to rediscover and actionable; merge or remove it when that stops being true. Never copy credentials, private identifiers or private operational details into working notes.

## Easy-to-miss boundaries

- Automatic half enrollment must reuse existing full and half-enrolled people; human review labels are evaluation truth, not runtime routing. [plan.md](plan.md) owns the three states and the capture–rate–match–update goal; the anonymous pilot is not that completed lifecycle.
- Passive evaluation is agent-owned; human label entry is allowed when explicitly requested. Keep supplied labels outside live state and report missing independent evidence as unknown accuracy, not zero errors.
- Quiet live FPS does not establish loaded capacity; report completed work and evidence limits with performance claims.
- Start Passage research at [passage.md](pipeline/passage/passage.md). Use the installed cameras and existing hardware. Close any branch that needs a new device and continue with a software approach.
- Make multi-scene Passage heavy runs resumable at a scene/arm boundary, persist compact features or supervision instead of retaining decoded frames/masks across the run, and stop once a frozen acceptance gate is mathematically unreachable.
- Before freezing a new Passage experiment helper, commit the helper bytes, then run `dev.ps1 validate passage-freeze --helper <helper>`; the guard requires the helper to be tracked and clean against `HEAD` and catches resolvable import/attribute wiring errors without opening scores. After freezing, rerun it with `--receipt` to verify the receipt, worktree helper, and committed helper still agree. Use `--allow-uncommitted` only for drafting checks that do not authorize a scientific freeze or score.
- Before training a new Passage ownership/partition learner, first prove the proposed representation is sufficient with an oracle bound, then test held-family ownership/separability on training-only cached features; open a consumed external gate only after both cheaper bounds pass.
- Zeroed Passage input weights can regrow when an expert is unfrozen; preserve intended exclusions during optimization and verify field invariance afterward.
- Review and labeling follow [Recording review](pipeline/passage/passage.md#recording-review), including the buffered loop and source-frame label contract. Saved labels/observations are durable; `pipeline/passage/review/output/video_reviews/` is disposable.
- Vercel Git projects use separate UI roots, `ui/enrollment` and `ui/dashboard`, each with its own `vercel.json`. Keep enrollment access to the shared root `backend/` pnpm workspace enabled; GitHub integration is the normal deployment path. When using the Vercel CLI in a monorepo, run it from the repository root with the correct project linked. Use previews unless production is requested.
