# Enrollment performance harness

This dev-only page replays a real video through the production `loadFaceTracker`
and `startScan` code. It measures cold tracker readiness, delivered-frame cadence,
MediaPipe task time, guidance UI work, captures, JPEG encoding, hashing, payload
sizes and browser long tasks. It does not call Convex or R2, so network timing is
kept separate from the deterministic camera/CPU/GPU path.

1. Keep source replay videos under ignored `ui/enrollment/data/`; the retained
   default is `data/replay-sources/adversarial-fast-motion.MOV`. Pass another
   Vite-served source with `?video=/data/...` when needed.
2. Run `pnpm --dir ui/enrollment dev -- --host 127.0.0.1`.
3. Open `/experiment/perf-harness/` in the browser/device being measured.

The page starts tracker warm-up immediately, as the production name screen does,
then plays the video without an inference FPS cap. Source replays belong in
ignored `data/`; generated benchmark output belongs in ignored `output/` and may
be deleted by `dev.ps1 clean`. Commit only durable conclusions to `receipts/`.
