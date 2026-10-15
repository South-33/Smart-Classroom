This is the project's AGENTS.md

## Working here
- Laptop is for developing, Jetson is the real pilot edge device, numbers and optimization needs to be done on the jetson properly.
- Keep `D:\Project\SmartCampus2` on `main`, including through DevSpace or other harnesses; `main` is the only long-lived branch. Check directory, status and worktrees before writing. Preserve unrelated changes.
- Agents may use temporary worktrees and temporary branches when needed. Before finishing, merge completed work back into `main`, verify the integrated result, and remove their temporary worktrees and branches.
- Use `dev.ps1` for common commands and `dev.ps1 jetson ...` for hardware. Machine-specific state stays ignored under `.codex/`; new generated files stay in their owner's `output/`. Move existing durable data only with all its readers.
- Never use the repository parent (`D:\Project`) as scratch or transfer storage. Temporary patches, diffs, tarballs, copied source trees, one-off probes and handoff bundles belong under repo-local `tmp/` (cleaned by `dev.ps1 clean`) or the OS temp directory, and must be removed before finishing.
- Keep decisions and open work in existing owner documents; do not recreate `plan.md`. Quiet live FPS does not establish loaded capacity.
- Default to a short edit → focused check → deploy loop. Use full verification for broad changes; routine work needs no approval, documentation or benchmark ceremony. Keep tests and guards for real failure cases: hardware, live correctness, protected data, irreversible actions and honest evaluation claims.
- Commit and push useful checkpoints. Local experiments and small Jetson updates may use uncommitted files; verify the files actually sent. Full deployment records and checks all sent files.
- Jetson iteration, including service restarts, is allowed. Prefer off-path `/tmp` benchmarks when live services are unnecessary, restore intended services afterward, and use Jetson evidence for Jetson performance claims.
- Before adding a flag, mode, helper, model route or document, check whether an existing owner can do the job. Git history owns retired experiments; remove rejected active machinery rather than creating archive folders or parallel implementations.
- Put a code trial in `experiment/<question>/` under the smallest changed owner. Before finishing, integrate accepted code, keep useful measurements and lessons with that owner, then remove the trial. Labels, observations and recordings are durable data; do not treat them as scratch files.
- When finishing work, keep accepted code and useful evidence with its owner, remove your temporary code/output, and restore any services you stopped.

## Design decisions
- Worker first: identify the data and operations needed to build, change, diagnose, verify and recover the system. Improve the existing harness when required evidence is missing instead of guessing.
- Manager second: provide those needs through clear owners, a few powerful tools, simple defaults and accessible raw evidence. Combine or remove duplicate code, configs, docs and low-value tests; extra machinery must earn its cost.
- Shared work: one owner computes a result once for the same inputs and settings, then consumers read it. Reuse prepared data and published results instead of repeating work per consumer. Preserve freshness, quality and buffer lifetime; different required outputs can need different work.

## Read the owner before changing its domain

| Change | Read first |
| --- | --- |
| Shared inference, scheduling, tracking, pose, recognition, recording or validation | [pipeline/pipeline.md](pipeline/pipeline.md) |
| Passage runtime, review, training or evaluation | [pipeline/passage/passage.md](pipeline/passage/passage.md) |
| Cameras or exposure | [pipeline/production/cameras/cameras.md](pipeline/production/cameras/cameras.md) |
| Jetson deployment, operations or recovery | [jetson/jetson.md](jetson/jetson.md) |
| Classroom devices or automation | [classroom/classroom.md](classroom/classroom.md) |
| Dashboard UI, API or streaming | [ui/dashboard/dashboard.md](ui/dashboard/dashboard.md) |

Read both owners when work crosses domains. Update the owner when a decision changes; retain receipts only for reusable measurements needed to compare or reproduce a result. One-off checks belong in Git history; current inventories belong in status/audit commands. Keep `README.md` public-facing and this file limited to actionable working memory.

## Easy-to-miss boundaries

- Passage trains and calibrates on synthetic data only. Real recordings are visual-review and evaluation evidence; reproduce failures synthetically before model work. The Jetson archive is the primary source for expanding coverage, not just the committed benchmark.
- Zeroed Passage input weights can regrow when an expert is unfrozen; preserve intended exclusions during optimization and verify field invariance afterward.
- Review and labeling follow [Recording review](pipeline/passage/passage.md#recording-review), including the buffered loop and source-frame label contract. Saved labels/observations are durable; `pipeline/passage/review/output/video_reviews/` is disposable.
- Vercel CLI runs from the repo root, where `vercel.json` owns the build. Use previews unless production is requested. CLI deployment requires the Git commit author's linked Vercel identity to have project access; GitHub integration is the normal path.
