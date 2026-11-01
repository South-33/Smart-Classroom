# Enrollment website

## Student flow

The student enters a name, allows the front camera, then captures four poses:
frontal, chin up, moderate left and moderate right. Frontal establishes the
neutral pose. Green means an exact camera frame passed browser capture checks.
The final success screen appears after all four uploads succeed and Convex accepts
the complete upload manifest. Jetson verification continues in the background.

## Browser loop

Keep this path simple. The browser renders the camera directly in `<video>`.
JavaScript never redraws the preview.

`requestVideoFrameCallback` owns tracking when available, with a small
`requestAnimationFrame` fallback for older browsers. A WebKit replay showed
`video.currentTime` can expose only about half of a 30 FPS video's distinct
updates, so do not replace rVFC with a `currentTime`-only loop. The frame is
copied once to a maximum-1280px source canvas. A 720px copy of that exact
frame runs MediaPipe. If the frame is accepted, those exact two canvases become
the source and processing upload inputs; there is no post-acceptance image copy
or second 720px resize. The higher-detail 1280px retained source remains
available for candidate quality checks and fallback processing. On real
1080x1920 phone captures in WebKit, 720px tracking cut median model time from
about 19 ms to 12 ms without materially changing pose estimates. There is no
inference queue, FPS cap, worker hop, pose hold, motion-history gate or candidate state.
A current 180-frame desktop replay also did not justify lowering it: 640 saved
only about 0.1 ms median / 0.4 ms p95 end-to-end versus 720 while yaw differed
from the 720 result by about 1.9 degrees at p95. Keep 720 unless a device-class
benchmark shows a material win without changing pose decisions.

The guidance heat is not React state. It updates CSS directly, and repeated
rounded heat buckets are not written again. React handles product events only:
camera/model readiness, accepted poses, errors and page stages. The old
five-landmark marker canvas was removed: it added per-frame drawing and visual
clutter without affecting a capture decision. Live heat uses flat border/dot
color rather than animated or heat-dependent glow, so a guidance update does
not create extra paint decoration. The raw capture geometry remains immediate,
but visual heat passes through a 70 ms time-based low-pass filter and 5-degree
hue buckets. Pose heat has a flat maximum across the valid 20-30 degree band,
so small tracker noise inside an already-good angle cannot make the cue flicker.
The text follows whichever pending pose the student is actually approaching;
after an overshoot it asks them to turn slightly back (or lower the chin) rather
than continuing to tell them to move farther in the wrong direction.

MediaPipe Face Landmarker is pinned to `@mediapipe/tasks-vision@1.0.1`, the
runtime used by the stable August-October phone flow. Load and warm the model
while the name screen is visible. After name submission, camera startup can run
in parallel with any remaining model initialization. Use GPU first and fall back
to CPU only if GPU initialization or warm-up fails. On the real 30 FPS phone
video, a WebKit proxy measured warmed GPU tracking at about 18 ms median / 37 ms
p95 versus CPU at about 39 ms median / 65 ms p95. GPU warm-up was slower, so
start it on the name screen rather than slowing the live tracker. Keep
`numFaces: 2` so enrollment can reject a second visible person. A November 1
replay confirmed that one-face landmarking is cheaper, but adding a separate
320px face detector made the combined path about the same or slightly slower
than one `numFaces: 2` landmarker. Dynamically changing `numFaces` was much
slower again. Keep one landmarker and one inference path rather than another
model or mode switch. If more than one face is found, show only `Keep only one
face in frame`.

There is no application-side inference FPS cap. In a synthetic 60 FPS replay
of the slow phone enrollment, the lean production loop processed about 59.3
frames/s with 9.0 ms median / 12.3 ms p95 Face Landmarker time and completed
the same four poses in about 4.48 seconds. A real 30 FPS camera can therefore
still report about 30 analyses/s simply because it only delivers 30 new frames/s.

Camera constraints prefer front 1920x1080 at 60 FPS but are not requirements.
Accept the mode the browser actually negotiates. If preferred constraints fail,
retry once with only `facingMode: "user"`. Debug diagnostics show both actual
FPS and the track's advertised maximum (`@30 MAX60`, for example). Do not force
60 FPS after startup: Safari may only offer that rate by reducing capture
resolution, while a sharp 1080p source is more valuable for enrollment.

## Capture checks

Every analyzed frame can become a capture immediately. There is no hold timer or
multi-frame confirmation state. A frame must have one face, fit the oval, use a
sane face scale/center, match the requested neutral-relative pose, avoid severe
inner-face shadow or highlight clipping, and pass an exact-frame inner-face
focus check.

Pose/geometry is checked before source-resolution image quality. Lighting and focus
only run after a frame is already inside the requested pose band. The
focus/lighting crop comes directly from stable Face Landmarker points around
the eyes, nose and mouth, so hair, ears, jaw, shirt and background are excluded.
One 192x192 crop/readback supplies both exposure clipping and focus detail;
there is no separate lighting canvas.
Lighting rejects clipping rather than absolute mean face brightness: more than
30% of the crop near black or 20% near white fails. This avoids treating skin
tone itself as exposure. Detail loss from dim/noisy capture is still rejected by
the focus gate.
Focus uses nine inner-face tiles and takes their median detail score. Requiring
five of nine tiles to carry detail means one sharp eye or glasses edge cannot
carry an otherwise smeared frame, while naturally low-texture cheek/chin tiles
do not veto a sharp oblique pose. Frontal must score at least 100. Later poses
must score at least 100 and at least 60% of the accepted frontal focus, capped at
200. There is no previous-frame head-speed classifier. If a target frame is not
sharp enough, show one stable `Hold still` instruction and check the next newest
frame automatically. Sharp pixels can still be accepted immediately while the
student is moving.

The November 1 iPhone replay in
[`receipts/iphone-motion-gate-20261101.json`](receipts/iphone-motion-gate-20261101.json)
keeps the threshold strict while removing pose-content bias. On the retained
slow replay, median-tile frontal focus was 205, making the current later floor
123; right, left and up passed at 256, 149 and 248, completing all four captures
at 4.47 seconds. On the intentionally abrupt 15.43-second source, the best
angle-matching later medians were only 75 left, 39 right and 24 up, so it still
captured frontal only. The exact slow four-frame set completed the real
enrollment verifier 4/4 from both 720 processing derivatives and retained source
images. With the tuned focus metric, retaining passing frames until scan
completion selected the same later-pose frames on this replay: the first right
frame was already the sharpest passing right frame, while left and up each had
only one passing frame before completion. A candidate buffer therefore adds
state without a demonstrated image or recognition benefit, so the browser still
accepts the first exact frame that clears the gates.

A fresh Chromium replay exposed why 65% was unnecessarily session-sensitive:
the same frontal pose scored 244, which raised a 65% later floor to 158.6 and
rejected the otherwise-good left frame at 149. At 60%, the floor is 146.4. Two
fresh slow replays then completed the same four captures in about 4.50 seconds,
while the abrupt-motion replay still captured only frontal. This is a relative
normalization adjustment, not a relaxation of the absolute 100 focus floor.

The same fresh replay measured the guidance presentation separately from capture
logic. On the normal scan, time smoothing reduced cumulative hue movement from
about 1130 to 810 degrees (about 28%) while UI work remained about 3 ms over the
4.5-second scan. The abrupt replay dropped from about 3250 to 2240 degrees
(about 31%) and remained incomplete. Capture pose/focus decisions do not use the
smoothed values.

The Jetson still re-detects the person/face geometry and runs the enrollment
crop, embedding, consistency and final acceptance itself. The browser score is
only capture evidence; it does not replace Jetson verification.

Left/right yaw is 20-30 degrees relative to frontal neutral. Chin-up pitch is
20-30 degrees relative to neutral. These are MediaPipe estimates, not calibrated
physical angles. The browser is only a usability gate; Jetson re-detects and
verifies the accepted images independently.

These bands were selected from a 30 FPS replay tournament using the real phone
enrollment video, current production enrollment embeddings, and 53 fixed
classroom probes from Sessions 2 and 4. The first valid 20-30 degree four-pose
set matched 47/53 probes with no wrong-identity accepts, versus 43/53 for the
older low-angle gates, while adding about 0.1 seconds to this scripted motion.

## Upload boundary

Each accepted pose immediately encodes a source JPEG up to 1280px at quality
0.92 and a maximum-720px processing derivative at quality 0.88, then pre-uploads
both to Cloudflare R2. On the four selected iPhone frames, quality 0.88 reduced
the processing payload from 171,251 to 140,965 bytes (about 18%) while the
production verifier remained 4/4 and the retained Session 4 holdout remained
32/35 with zero wrong identities. Quality 0.80 reduced bytes further but dropped
the holdout to 31/35, so do not chase compression past the verified point.
Upload work must not block tracking.

Do not remove the source-canvas copy just to save a draw. The
measured source-plus-downscale copy cost was only about 0.2-0.3 ms p50 /
0.4-0.5 ms p95 on these clips. Keeping it preserves the stronger guarantee that
tracking, quality checks and saved pixels all derive from the same source canvas.

The retained source is capped at 1280px rather than the camera's full 1920px
mode. On the real 1080x1920 four-pose phone captures, 1280 cut the four source
JPEGs from 1,439,789 to 521,806 bytes while the production enrollment verifier
still completed 4/4 and the retained Session 4 holdout improved from 31/35 to
32/35 with zero wrong identities. 960px and 720px saved more bytes but returned
to 31/35, so 1280 is the measured source sweet spot. Keep the camera request at
high resolution; downscale only the retained source so camera negotiation and
the preview are not weakened.

Pre-upload does not publish an enrollment. Only after all four captures and all
four uploads succeed does the browser call `enrollment:markFramesUploaded` once
with hashes, sizes, pose labels, timestamps and capture metadata. At that point
the browser shows success and the student is done. Only then does the Jetson
worker see the session as ready; its verification must not hold the student on
the Finishing screen.

If the student abandons a session, backend-owned expiry cleanup cancels the
unfinished session and removes its reserved R2 objects. Do not rely on browser
unload handlers for cleanup on iOS.

Recovery is component-scoped rather than restart-everything:

- Camera end/startup failure keeps the same enrollment run and accepted poses.
  Retry opens only the camera again and continues with the missing poses.
- Face-tracker failure keeps the same run, restarts the tracker, then resumes
  the missing poses. Existing JPEG encodes/uploads are not discarded.
- Network/setup/R2 failure keeps compressed JPEGs in memory, requests fresh
  signed URLs for the same immutable session, and retries upload without a new
  scan. The UI explicitly says this guarantee lasts only while the page stays
  open.
- If a rare JPEG encode failure leaves a non-frontal pose without a compressed
  frame, retry keeps the good captures and rescans only that missing pose. If
  the frontal frame is missing, clear the pose set and rescan all four because
  the later buckets depend on that neutral baseline.
- Start over, unmount, or run replacement aborts in-flight R2 requests and stops
  camera work. A canceled request is not reported as a network/CORS failure.

Never depend on unload, `online`/`offline`, or background-tab events for
correctness. The recoverable artifacts are the in-memory compressed frames and
the backend-owned unfinished session; backend expiry remains the cleanup owner
if the page is actually abandoned.

## Jetson boundary

Jetson owns authoritative face re-detection, alignment, PAD, AdaFace embedding,
identity consistency and final acceptance. Browser pose metadata can help route
known capture buckets, but it never replaces Jetson verification.

The phone alignment receipt at
`../../jetson/receipts/phone-enrollment-20261031.json` covers retained phone
captures and 720px derivatives. It is not population or device-diversity proof.

## Verification

For browser hill-climbing, use the dev-only harness at
`experiment/perf-harness/`. It imports the production tracker and scan loop,
starts model warm-up at the simulated name screen, replays a real video without
an inference cap, and reports tracker time, delivered-frame cadence, guidance UI
work, capture timing, JPEG encoding, hashing, payload bytes and long tasks. Raw
results stay in ignored `output/`; durable conclusions belong in `receipts/`.

Run:

    pnpm --dir ui/enrollment test
    pnpm --dir ui/enrollment build
    pnpm --dir backend typecheck
    pnpm --dir backend test
    .\dev.ps1 test pipeline/recognition/test/test_hosted_enrollment.py -q

Use `?debug=1` only for device profiling. Diagnostics may contain camera mode,
tracker delegate, inference FPS and task latency; never include names, photos or
session capabilities.
