This is the project's AGENTS.md

## Working here

- Keep `D:\Project\SmartCampus2` on `main`, including through DevSpace or other harnesses; `main` is the only long-lived branch. Check directory, status and worktrees before writing. Preserve unrelated changes.
- Agents may use temporary worktrees and temporary branches when needed. Before finishing, merge completed work back into `main`, verify the integrated result, and remove their temporary worktrees and branches.
- Use `dev.ps1` as the developer front door and `dev.ps1 jetson ...` for hardware. Machine-specific state stays ignored under `.codex/`; generated experiments and media stay under `output/`.
- This is a pilot. Prefer short, reversible changes and checks relevant to the change. Add guards only for hardware, live correctness, protected data/credentials, irreversible actions or honest evaluation claims; routine deployment does not require a research qualification cycle.
- Commit and push coherent checkpoints. Local experiments and narrow Jetson updates may use working-tree bytes; verify the actual deployed payload. Full deployment records and verifies its payload.
- Jetson iteration, including service restarts, is allowed. Prefer off-path `/tmp` benchmarks when live services are unnecessary, restore intended services afterward, and use Jetson evidence for Jetson performance claims.
- Before adding a flag, mode, helper, model route or document, check whether an existing owner can do the job. Git history owns retired experiments; remove rejected active machinery rather than creating archive folders or parallel implementations.

## Read the owner before changing its domain

| Change | Read first |
| --- | --- |
| Shared inference, scheduling, tracking, pose, recognition, recording or validation | [docs/engineering.md](docs/engineering.md) |
| Passage runtime, review, training or evaluation | [docs/passage.md](docs/passage.md) |
| Cameras or exposure | [docs/cameras.md](docs/cameras.md) |
| Jetson deployment, operations or recovery | [jetson/jetson.md](jetson/jetson.md) |
| Classroom devices or automation | [classroom-automation/classroom-automation.md](classroom-automation/classroom-automation.md) |

Read both owners when work crosses domains. Update the owner when a decision changes; keep measurements in receipts and current inventories in their status/audit commands. Keep `README.md` public-facing and this file limited to actionable working memory.

## Easy-to-miss boundaries

- Passage trains and calibrates on synthetic data only. Real recordings are visual-review and evaluation evidence; reproduce failures synthetically before model work. The Jetson archive is the primary source for expanding coverage, not just the committed benchmark.
- For requests to review or label recording data, start with `dev.ps1 jetson passage-review prompt`; it owns the workflow. Video is the usual starting point; its image pages support comparisons and image-only tools. Label burned-in source frames; saved labels/observations are durable and `output/passage/video_reviews/` is disposable.
- Vercel CLI runs from the repo root, where `vercel.json` owns the build. Use previews unless production is requested. CLI deployment requires the Git commit author's linked Vercel identity to have project access; GitHub integration is the normal path.
