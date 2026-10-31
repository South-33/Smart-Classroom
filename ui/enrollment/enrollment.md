# Enrollment website

## Student flow

The student enters a name, allows the front camera and completes four automatic
captures: hidden neutral frontal, chin up, moderate left and moderate right.
Only up/left/right have visible progress dots. Live guidance warms from red to
yellow. Green means a photo was accepted; it never means only that a tracker
result once existed. The UI shows success only after Jetson enrollment completes.

## Browser ownership

The browser only acquires usable face photos. MediaPipe supplies face count,
landmarks and pose estimates. A small capture policy checks one face, visible
framing, broad exposure limits and the requested pose. The Jetson remains the
owner of face re-detection, alignment, PAD, AdaFace embedding, template creation
and final enrollment acceptance.

Capture neutral first. Left/right yaw must be 15-30 degrees relative to neutral,
and chin-up pitch must be 16-28 degrees relative to neutral. These are approximate
MediaPipe outputs, not calibrated physical angles. A pose must remain valid for
at least three distinct camera frames over 220 ms. The next camera frame is then
frozen, analyzed again from those exact pixels, and checked for face-only
sharpness on a 160px crop. The provisional Laplacian-variance floor remains 80.
Only that frozen source can become the accepted JPEG.

Live tracking uses a maximum-512px canvas. Full-resolution pixels are frozen only
for a capture candidate, not for every inference. Tracking schedules one camera
frame only after the prior analysis finishes. `requestVideoFrameCallback` is the
preferred scheduler, with requestAnimationFrame as a compatibility fallback.
There is no inference queue and no live GPU/CPU retuning.

Face Landmarker V2 remains the one browser model. Two-face detection is retained
to reject bystanders; MediaPipe's built-in smoothing is disabled when tracking
more than one face. A small time-based adaptive filter stabilizes visible pose,
five facial markers, framing and heat; it resets when the face disappears.
The final frozen capture still uses raw landmarks and quality checks. Video-frame
freshness prefers `presentedFrames` over potentially repeated media timestamps.

Lighting guidance rejects only severe near-black or clipped-highlight face crops.
The browser does not try to duplicate the Jetson's final biometric quality model.
Sharpness is measured only on capture candidates. Missing or stalled tracking
clears live landmarks and heat immediately; already accepted photos remain saved.

## Tracker lifecycle

Begin loading the pinned MediaPipe Face Landmarker while the student enters a
name. Camera permission starts only after name submission. Prefer the front 1080p
camera with broad fallbacks.

One MediaPipe instance runs in a **classic Web Worker** where supported.
The pinned `@mediapipe/tasks-vision@1.2.0` module-worker path still failed with
`ModuleFactory not set` in Chromium testing; the classic worker uses the pinned
bundle and version-matched WASM. Warm the tracker once during name entry, before
live camera analysis. Try GPU first, then CPU if initialization or its warm-up
inference fails. A worker initialization/inference failure switches once to a
main-thread compatibility tracker. Do not add browser or hardware-specific
routing without measured evidence.

Desktop Chromium, Firefox and WebKit smoke tests exercised actual MediaPipe
inference (worker in Chromium/Firefox; foreground fallback in WebKit) and the
full four-pose scan/capture/JPEG flow using generated or prerecorded video.
This is not proof of physical iOS/Android performance, real face quality,
cloud upload or Jetson completion.

Tracker state is explicit: preparing, tracking, recovering or failed. A stalled
`requestVideoFrameCallback` switches to the compatibility frame scheduler. If
camera frames still do not advance, the scan fails visibly instead of leaving
static landmarks or stale colors on screen. Manual Retry keeps accepted photos
and the neutral calibration.

## Upload and recognition boundary

The browser reserves four Cloudflare R2 slots when a run starts. Each accepted
capture immediately encodes and uploads a source JPEG up to 1920px at quality
.92 and a maximum-720px processing derivative. The derivative reduces Jetson
transport/decode work; the worker can fall back to the verified source if needed.
Original source images remain the authoritative retained evidence for future
re-embedding.

After all four uploads finish, the browser calls `enrollment:markFramesUploaded`
once with hashes, byte counts, pose labels, capture timestamps and guidance.
Metadata is committed atomically with the uploaded manifest; do not re-reserve
the same R2 keys only to attach metadata. Upload Retry keeps compressed images
and requests fresh signed URLs.

New sessions use frontal, vertical, left_34 and right_34. The Jetson remains
backward-compatible with older three- and seven-view sessions. Trusted new
browser pose metadata uses completed hold evidence, exact-frame sharpness,
framing and neutral-relative pose. Older metadata keeps its legacy trust path.
The chin-up view is a product choice, not an independently proven recognition
gain. Do not weaken PAD or identity thresholds just to make enrollment pass.

The [phone alignment check](../../jetson/receipts/phone-enrollment-20261031.json)
covered seven retained phone sources and their 720px derivatives. It does not
establish device diversity, physical iPhone/Android performance, cloud completion
or population recognition accuracy.

## Deployment and diagnosis

Deploy the backward-compatible Convex upload-manifest change and compatible
Jetson worker before the browser version that sends the new metadata shape.
Vercel and Convex deployments are separate. Vercel receives only the public
`VITE_CONVEX_URL`; never put administrative credentials in a `VITE_` variable.
The enrollment Vercel root is `ui/enrollment` and must retain access to the
shared `backend/` pnpm workspace.

Cloudflare R2 browser PUTs require CORS for the exact enrollment origin, `PUT`
and `Content-Type`. A Safari `Load failed` can mean CORS, network blocking or an
expired signature; inspect the failed request rather than guessing its cause.
Do not apply an R2 lifecycle rule that violates the institution's biometric
retention and erasure policy.

Add `?debug=1` for device profiling. Diagnostics may show tracker type/delegate,
analysis FPS, task latency, camera settings and current pose/quality state. They
must not include the student's name, session capability or photos.

Verify with:

    pnpm --dir ui/enrollment test
    pnpm --dir ui/enrollment build
    pnpm --dir backend typecheck
    pnpm --dir backend test
    .\dev.ps1 test pipeline/recognition/test/test_hosted_enrollment.py -q

Desktop browser checks do not replace physical iOS/Android qualification.
